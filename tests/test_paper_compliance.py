"""
Comprehensive Verification Tests for TinyAI Research Paper Compliance.

Covers:
1. Leakage-free splitting & chronological ordering (Section V-A & V-B)
2. Tree probability -> two-class logit [0, ln(p/(1-p))] transformation (Section IV-B)
3. Eq. 3 KL-divergence distillation loss (Section IV-B)
4. Physical structured neuron removal rebuilding smaller dense layers (Section IV-C)
5. Dynamic & Static INT8 ONNX quantization + operator inspection (Section IV-D)
6. All 6 stage permutations with STE QAT (Section IV-E)
7. Validation-driven constrained scheduler & explicit infeasibility (Section III & IV-F)
8. Size-matched GBDT truncation (B7) & Wilcoxon + Holm-Bonferroni stats (Section V-C & V-E)
"""

import os
import numpy as np
import pytest
import torch

from pipeline.datasets import generate_credit_card_fraud, load_benchmark_dataset
from pipeline.teacher import TeacherPipeline, prob_to_two_class_logits, train_size_matched_gbdt
from pipeline.distillation import CompactStudentMLP, distillation_loss_fn
from pipeline.pruning import prune_structured_neurons, calculate_model_sparsity
from pipeline.quantization import QuantizationEngine
from pipeline.compression_runner import execute_student_pipeline
from pipeline.scheduler import (
    ValidationDrivenScheduler,
    SchedulerConstraints,
    ALL_STAGE_PERMUTATIONS,
)
from pipeline.evaluation import (
    compute_risk_loss,
    select_optimal_threshold,
    paired_wilcoxon_holm,
)


def test_leakage_free_chronological_split():
    bundle = generate_credit_card_fraud(n_samples=600, random_state=42)
    # Time is column 0; chronological split means max(train Time) <= min(val Time) <= min(test Time)
    assert np.max(bundle.X_train[:, 0]) <= np.min(bundle.X_val[:, 0]) + 1e-5
    assert np.max(bundle.X_val[:, 0]) <= np.min(bundle.X_test[:, 0]) + 1e-5
    assert bundle.metadata["leakage_free"] is True


def test_two_class_logit_transform_reproduces_prob():
    probs = np.array([0.05, 0.25, 0.5, 0.85, 0.99], dtype=np.float32)
    two_logits = prob_to_two_class_logits(probs)
    assert two_logits.shape == (5, 2)
    assert np.allclose(two_logits[:, 0], 0.0)
    # Softmax at T=1 must reproduce [1 - p, p]
    exp_l = np.exp(two_logits)
    softmax_p = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    assert np.allclose(softmax_p[:, 1], probs, atol=1e-5)


def test_eq3_kl_distillation_loss_matches_two_class_formulation():
    z_s = torch.tensor([0.5, -1.2, 2.0], dtype=torch.float32)
    z_t = torch.tensor([0.8, -0.9, 1.5], dtype=torch.float32)
    y = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    z_t_2 = torch.stack([torch.zeros_like(z_t), z_t], dim=-1)

    loss_1d = distillation_loss_fn(z_s, z_t, y, temperature=3.0, alpha=0.7, gamma=0.0)
    loss_2d = distillation_loss_fn(z_s, z_t_2, y, temperature=3.0, alpha=0.7, gamma=0.0)
    assert torch.allclose(loss_1d, loss_2d, atol=1e-6)
    assert float(loss_1d.item()) > 0.0


def test_physical_structured_pruning_rebuilds_smaller_dense_layers(tmp_path):
    student = CompactStudentMLP(in_features=12, hidden_dims=(32, 16))
    before = calculate_model_sparsity(student)
    assert before["hidden_dims"] == [32, 16]

    prune_stats = prune_structured_neurons(student, pruning_ratio=0.50, min_units=4)
    assert prune_stats["pruning_mode"] == "structured_physical"
    assert prune_stats["hidden_dims"] == [16, 8]
    assert student.hidden_dims == (16, 8)
    assert prune_stats["retained_params"] < prune_stats["original_params"]
    # Physically pruned dense layers have no zero-masking sparsity
    assert prune_stats["total_params"] == prune_stats["nonzero_params"]

    # Forward pass and ONNX export still work with reduced dimensions
    x = torch.randn(4, 12)
    out = student(x)
    assert out.shape == (4,)


def test_all_six_permutations_and_static_int8(tmp_path):
    bundle = load_benchmark_dataset("bank_marketing", n_samples=400, random_state=42)
    n_feats = bundle.X_train.shape[1]
    teacher = TeacherPipeline(in_features=n_feats, model_type="lightgbm", random_seed=42)
    teacher.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, n_estimators=20)
    t_logits = teacher.predict_logits(bundle.X_train)

    assert len(ALL_STAGE_PERMUTATIONS) == 6
    for idx, perm in enumerate(ALL_STAGE_PERMUTATIONS):
        q_mode = "static" if idx % 2 == 1 else "dynamic"
        res = execute_student_pipeline(
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_val=bundle.X_val,
            y_val=bundle.y_val,
            teacher_train_logits=t_logits,
            stage_order=list(perm),
            output_dir=str(tmp_path),
            artifact_prefix=f"perm_{idx}",
            in_features=n_feats,
            pruning_ratio=0.25,
            quantization_mode=q_mode,
            quantization_bits=8,
            stage_epochs=2,
            fine_tune_epochs=1,
            random_seed=42,
        )
        assert res["executed_stages"] == list(perm)
        assert os.path.exists(res["effective_onnx_path"])
        assert res["operator_report"]["valid"] is True
        assert res["operator_report"]["has_int8_ops"] is True
        _, probs = QuantizationEngine.predict_onnx(res["effective_onnx_path"], bundle.X_test)
        assert probs.shape == (len(bundle.X_test),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_scheduler_explicit_infeasibility_and_feasible_selection(tmp_path):
    bundle = load_benchmark_dataset("home_credit", n_samples=400, random_state=42)
    teacher = TeacherPipeline(in_features=20, model_type="lightgbm", random_seed=42)
    teacher.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, n_estimators=20)
    t_logits = teacher.predict_logits(bundle.X_train)
    t_val_p = teacher.predict_proba(bundle.X_val)
    t_thr = select_optimal_threshold(bundle.y_val, t_val_p, cost_fn=5.0, cost_fp=1.0)
    t_risk = compute_risk_loss(bundle.y_val, t_val_p, threshold=t_thr, cost_fn=5.0, cost_fp=1.0)

    grid = ValidationDrivenScheduler.build_candidate_grid(compact=True)[:3]

    # 1. Impossible size budget B_max = 0.1 KB -> MUST report infeasibility, not relax
    infeas_res = ValidationDrivenScheduler.select_configuration(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        teacher_train_logits=t_logits,
        teacher_val_l_risk=t_risk,
        constraints=SchedulerConstraints(b_max_kb=0.1, cost_fn=5.0, cost_fp=1.0, epsilon=1.0),
        output_dir=str(tmp_path / "infeas"),
        candidate_grid=grid,
        stage_epochs=2,
        fine_tune_epochs=1,
        n_latency_warmup=3,
        n_latency_iters=10,
    )
    assert infeas_res.feasible is False
    assert infeas_res.selected is None
    assert len(infeas_res.infeasibility_reasons) > 0

    # 2. Achievable budget -> selects minimum J(c)
    feas_res = ValidationDrivenScheduler.select_configuration(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        teacher_train_logits=t_logits,
        teacher_val_l_risk=t_risk,
        constraints=SchedulerConstraints(
            b_max_kb=20.0, m_max_mb=2048.0, t_max_ms=10.0, cost_fn=5.0, cost_fp=1.0, epsilon=2.0
        ),
        output_dir=str(tmp_path / "feas"),
        candidate_grid=grid,
        stage_epochs=2,
        fine_tune_epochs=1,
        n_latency_warmup=3,
        n_latency_iters=10,
    )
    assert feas_res.feasible is True
    assert feas_res.selected is not None
    assert feas_res.random_feasible is not None
    min_j = min(c.objective_j for c in feas_res.all_candidates if c.feasible)
    assert feas_res.selected.objective_j == min_j


def test_size_matched_gbdt_and_wilcoxon_holm(tmp_path):
    bundle = load_benchmark_dataset("bank_marketing", n_samples=400, random_state=42)
    teacher = TeacherPipeline(in_features=16, model_type="lightgbm", random_seed=42)
    teacher.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, n_estimators=60)

    b7 = train_size_matched_gbdt(
        teacher=teacher,
        X_val=bundle.X_val,
        b_max_bytes=12 * 1024,
        artifact_path=str(tmp_path / "b7.txt"),
    )
    assert b7["n_trees"] >= 1
    assert b7["size_bytes"] <= 12 * 1024

    stats_res = paired_wilcoxon_holm(
        {"ds1": [0.81, 0.82, 0.83, 0.84, 0.85, 0.86]},
        {"ds1": [0.75, 0.76, 0.77, 0.78, 0.79, 0.80]},
        higher_is_better=True,
    )
    assert stats_res["ds1"]["wins"] == 6
    assert stats_res["ds1"]["p_value_holm"] < 0.05

