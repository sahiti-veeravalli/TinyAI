"""
Reproducible Experiment & Statistical Aggregation Harness for TinyAI (Paper Sections V & VI).

Executes all predeclared baselines and proposed method across datasets and >= 5 seeds:
- B0: Full GBDT teacher (LightGBM)
- B1: Compact FP32 student without KD
- B2: Student with KD only (FP32)
- B3: Student with structured pruning only (FP32)
- B4: Student with INT8 quantization only
- B5: Fixed combined pipeline (KD -> PRUNE -> QUANTIZE, fixed config)
- B6: All 6 candidate stage orders at fixed config (stage-order sensitivity)
- B7: Size-matched GBDT (truncated to <= B_max, plus sklearn ONNX runtime sensitivity check)
- B8: Logistic regression (exported to ONNX Runtime)
- B9: Random feasible candidate from the scheduler grid
- P : TinyAI validation-driven constrained scheduler

Produces:
- Raw per-seed/per-method records (`raw_runs.jsonl`)
- Aggregated Table V (mean +/- std, 95% CI, feasibility counts)
- Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction (P vs B5, B7, B9)
- Pre-declared decision rules H1 and H2 evaluation
- Ablation & sensitivity analyses (stage order, risk ratio, resource budget, runtime)
- Backwards-compatible `benchmarks.json` and `ablation.json` built purely from measured runs.
"""

import json
import os
import platform
import time
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from skl2onnx import to_onnx

from pipeline.datasets import load_benchmark_dataset, DatasetBundle
from pipeline.profiler import DatasetProfiler
from pipeline.teacher import TeacherPipeline, train_size_matched_gbdt
from pipeline.compression_runner import execute_student_pipeline
from pipeline.quantization import QuantizationEngine
from pipeline.evaluation import (
    evaluate_model_comprehensive,
    select_optimal_threshold,
    compute_risk_loss,
    summarize_across_seeds,
    paired_wilcoxon_holm,
    compute_objective_j,
    check_constraints,
)
from pipeline.scheduler import (
    ValidationDrivenScheduler,
    DomainAwareScheduler,
    SchedulerConstraints,
    CandidateConfig,
    ALL_STAGE_PERMUTATIONS,
)


DEFAULT_SEEDS: List[int] = [42, 101, 202, 303, 404]
DEFAULT_DATASETS: List[str] = [
    "credit_card_fraud",
    "census_income",
    "home_credit",
    "bank_marketing",
]


def _get_hardware_metadata() -> Dict[str, Any]:
    import torch
    import onnxruntime as ort
    import sklearn
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "sklearn_version": sklearn.__version__,
        "cpu_count": os.cpu_count(),
        "measurement_protocol": {
            "batch_size": 1,
            "intra_op_num_threads": 1,
            "provider": "CPUExecutionProvider",
            "runtime_note": (
                "Students and B8 execute on ONNX Runtime CPUExecutionProvider; "
                "B0/B7 GBDTs execute on native LightGBM single-thread runtime (reported as runtime confound), "
                "with B7_sklearn_onnx providing an ONNX Runtime tree-inference sensitivity check."
            ),
        },
    }


def _measure_gbdt_booster_latency(
    booster: Any,
    dummy_sample: np.ndarray,
    n_warmup: int = 50,
    n_iterations: int = 500,
) -> Dict[str, Any]:
    sample = np.asarray(dummy_sample, dtype=np.float32)
    if sample.ndim == 1:
        sample = sample.reshape(1, -1)
    elif sample.shape[0] > 1:
        sample = sample[:1]

    for _ in range(n_warmup):
        _ = booster.predict(sample, num_threads=1)

    latencies = []
    for _ in range(n_iterations):
        t0 = time.perf_counter()
        _ = booster.predict(sample, num_threads=1)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    arr = np.array(latencies, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "throughput_qps": round(float(1000.0 / max(mean_ms, 0.0001)), 1),
        "n_warmup": n_warmup,
        "n_iterations": n_iterations,
        "batch_size": 1,
        "threads": 1,
    }


def _eval_onnx_on_test(
    onnx_path: str,
    bundle: DatasetBundle,
    val_threshold: float,
    baseline_roc_auc: float,
    model_name: str,
    cost_fn: float,
    cost_fp: float,
    param_count: int = 0,
    nonzero_count: int = 0,
    sparsity: float = 0.0,
    n_warmup: int = 50,
    n_iterations: int = 500,
) -> Dict[str, Any]:
    size_bytes = os.path.getsize(onnx_path)
    lat_stats = QuantizationEngine.measure_onnx_latency(
        onnx_path, bundle.X_test[0], n_warmup=n_warmup, n_iterations=n_iterations
    )
    _, test_probs = QuantizationEngine.predict_onnx(onnx_path, bundle.X_test)
    metrics = evaluate_model_comprehensive(
        y_true=bundle.y_test,
        y_prob=test_probs,
        size_bytes=size_bytes,
        latency_stats=lat_stats,
        baseline_roc_auc=baseline_roc_auc,
        threshold=val_threshold,
        model_name=model_name,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        parameter_count=param_count,
        nonzero_count=nonzero_count,
        sparsity=sparsity,
    )
    out = metrics.to_dict()
    out["latency_stats"] = lat_stats
    out["operator_report"] = QuantizationEngine.inspect_onnx_operators(onnx_path)
    return out


def run_single_dataset_seed(
    dataset_id: str,
    seed: int,
    output_dir: str,
    n_samples: int = 4000,
    b_max_kb: float = 12.0,
    m_max_mb: float = 512.0,
    t_max_ms: float = 5.0,
    epsilon_risk: float = 0.25,
    stage_epochs: int = 12,
    fine_tune_epochs: int = 4,
    n_warmup: int = 50,
    n_iterations: int = 500,
    compact_grid: bool = True,
) -> Dict[str, Any]:
    """
    Executes B0..B9 and P for one (dataset_id, seed) pair and returns all measured records.
    """
    run_dir = os.path.join(output_dir, "runs", dataset_id, f"seed_{seed}")
    os.makedirs(run_dir, exist_ok=True)

    bundle = load_benchmark_dataset(dataset_id, n_samples=n_samples, random_state=seed)
    profile = DatasetProfiler.profile(
        bundle.X_train,
        bundle.y_train,
        feature_names=bundle.feature_names,
        categorical_indices=bundle.categorical_indices,
        cost_asymmetry=bundle.cost_fn_ratio,
        dataset_name=bundle.name,
    )

    cost_fn = float(bundle.cost_fn_ratio)
    cost_fp = 1.0
    pos_weight = min(cost_fn, 3.0)
    in_features = bundle.X_train.shape[1]
    scenario_epsilon = max(epsilon_risk, 0.03 * cost_fn)

    constraints = SchedulerConstraints(
        epsilon=scenario_epsilon,
        b_max_kb=b_max_kb,
        m_max_mb=m_max_mb,
        t_max_ms=t_max_ms,
        cost_fn=cost_fn,
        cost_fp=cost_fp,
    )

    records: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # B0: Full GBDT Teacher (LightGBM, calibrated probabilities)
    # ------------------------------------------------------------------
    teacher = TeacherPipeline(in_features=in_features, model_type="lightgbm", random_seed=seed)
    teacher.fit(
        bundle.X_train,
        bundle.y_train,
        bundle.X_val,
        bundle.y_val,
        class_weight_ratio=1.0,
        n_estimators=150,
        max_depth=6,
    )
    b0_path = os.path.join(run_dir, "b0_teacher.txt")
    b0_size_bytes = teacher.save_native_artifact(b0_path)
    b0_lat = teacher.measure_native_latency(bundle.X_test[0], n_warmup=n_warmup, n_iterations=n_iterations)
    b0_val_probs = teacher.predict_proba(bundle.X_val)
    b0_thr = select_optimal_threshold(bundle.y_val, b0_val_probs, cost_fn=cost_fn, cost_fp=cost_fp)
    b0_val_risk = compute_risk_loss(bundle.y_val, b0_val_probs, threshold=b0_thr, cost_fn=cost_fn, cost_fp=cost_fp)
    b0_test_probs = teacher.predict_proba(bundle.X_test)
    b0_metrics = evaluate_model_comprehensive(
        y_true=bundle.y_test,
        y_prob=b0_test_probs,
        size_bytes=b0_size_bytes,
        latency_stats=b0_lat,
        baseline_roc_auc=None,
        threshold=b0_thr,
        model_name="B0: Full GBDT Teacher (LightGBM)",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        parameter_count=teacher.get_param_count(),
        nonzero_count=teacher.get_param_count(),
    ).to_dict()
    teacher_roc = b0_metrics["roc_auc"]
    teacher_train_logits = teacher.predict_logits(bundle.X_train)

    records.append({
        "dataset_id": dataset_id,
        "seed": seed,
        "method": "B0",
        "feasible": True,
        "runtime": "lightgbm",
        "metrics": b0_metrics,
        "logit_interface_note": teacher.logit_interface_note,
    })

    # Helper for student-based baselines (B1..B5, B6 permutations)
    def run_student_baseline(
        method_id: str,
        label: str,
        stage_order: List[str],
        pruning_ratio: float = 0.0,
        quant_bits: int = 32,
        quant_mode: str = "dynamic",
        temp: float = 3.0,
        alpha: float = 0.65,
        use_kd: bool = False,
    ) -> Dict[str, Any]:
        res = execute_student_pipeline(
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_val=bundle.X_val,
            y_val=bundle.y_val,
            teacher_train_logits=teacher_train_logits if use_kd else None,
            stage_order=stage_order,
            output_dir=run_dir,
            artifact_prefix=method_id.lower(),
            in_features=in_features,
            student_hidden_dims=(32, 16),
            pruning_type="structured_neurons",
            pruning_ratio=pruning_ratio,
            distillation_temperature=temp,
            distillation_alpha=alpha if use_kd else 0.0,
            quantization_mode=quant_mode,
            quantization_bits=quant_bits,
            pos_weight=pos_weight,
            stage_epochs=stage_epochs,
            fine_tune_epochs=fine_tune_epochs,
            lr=4e-3,
            random_seed=seed,
        )
        eff_path = res["effective_onnx_path"]
        _, val_p = QuantizationEngine.predict_onnx(eff_path, bundle.X_val)
        thr = select_optimal_threshold(bundle.y_val, val_p, cost_fn=cost_fn, cost_fp=cost_fp)
        val_risk = compute_risk_loss(bundle.y_val, val_p, threshold=thr, cost_fn=cost_fn, cost_fp=cost_fp)

        sp = res["sparsity_info"]
        m_dict = _eval_onnx_on_test(
            onnx_path=eff_path,
            bundle=bundle,
            val_threshold=thr,
            baseline_roc_auc=teacher_roc,
            model_name=label,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
            param_count=int(sp.get("total_params", 0)),
            nonzero_count=int(sp.get("nonzero_params", 0)),
            sparsity=float(sp.get("global_sparsity", 0.0)),
            n_warmup=n_warmup,
            n_iterations=n_iterations,
        )
        feas, viol = check_constraints(
            l_risk_candidate=val_risk,
            l_risk_teacher=b0_val_risk,
            size_kb=m_dict["model_size_kb"],
            peak_memory_mb=m_dict["peak_memory_mb"],
            t95_ms=m_dict["latency_p95_ms"],
            epsilon=constraints.epsilon,
            b_max_kb=constraints.b_max_kb,
            m_max_mb=constraints.m_max_mb,
            t_max_ms=constraints.t_max_ms,
        )
        return {
            "dataset_id": dataset_id,
            "seed": seed,
            "method": method_id,
            "stage_order": stage_order,
            "quantization_mode": quant_mode if quant_bits == 8 else "fp32",
            "pruning_ratio": pruning_ratio,
            "feasible": feas,
            "constraint_violations": viol,
            "runtime": "onnxruntime",
            "onnx_path": eff_path,
            "fp32_onnx_path": res["fp32_onnx_path"],
            "metrics": m_dict,
        }

    # B1: Compact FP32 student without KD
    records.append(run_student_baseline("B1", "B1: Compact Student FP32 (No KD)", [], pruning_ratio=0.0, quant_bits=32, use_kd=False))
    # B2: Student with KD only (FP32)
    records.append(run_student_baseline("B2", "B2: Student + KD Only (FP32)", ["distillation"], pruning_ratio=0.0, quant_bits=32, temp=3.0, alpha=0.65, use_kd=True))
    # B3: Student with structured pruning only (FP32)
    records.append(run_student_baseline("B3", "B3: Student + Structured Pruning Only", ["pruning"], pruning_ratio=0.35, quant_bits=32, use_kd=False))
    # B4: Student with INT8 quantization only
    records.append(run_student_baseline("B4", "B4: Student + INT8 Quantization Only", ["quantization"], pruning_ratio=0.0, quant_bits=8, quant_mode="dynamic", use_kd=False))
    # B5: Fixed combined pipeline (KD -> PRUNE -> QUANTIZE)
    b5_rec = run_student_baseline(
        "B5", "B5: Fixed Combined Pipeline (KD->Prune->INT8)",
        ["distillation", "pruning", "quantization"],
        pruning_ratio=0.35, quant_bits=8, quant_mode="dynamic", temp=3.0, alpha=0.65, use_kd=True,
    )
    records.append(b5_rec)

    # B6: All 6 candidate stage orders with fixed configuration
    b6_perms = []
    for perm in ALL_STAGE_PERMUTATIONS:
        perm_list = list(perm)
        perm_tag = "_".join(s[0] for s in perm_list)
        rec = run_student_baseline(
            f"B6_{perm_tag}", f"B6: Order {'->'.join(perm_list)}",
            perm_list, pruning_ratio=0.35, quant_bits=8, quant_mode="dynamic", temp=3.0, alpha=0.65, use_kd=True,
        )
        rec["permutation"] = perm_list
        b6_perms.append(rec)
        records.append(rec)

    # Aggregate B6 summary (mean across all 6 orders for this seed)
    b6_best = min(b6_perms, key=lambda r: r["metrics"]["l_risk"])
    records.append({
        "dataset_id": dataset_id,
        "seed": seed,
        "method": "B6",
        "feasible": any(r["feasible"] for r in b6_perms),
        "runtime": "onnxruntime",
        "metrics": b6_best["metrics"],
        "all_permutations": b6_perms,
    })

    # ------------------------------------------------------------------
    # B7: Size-Matched GBDT (truncated to <= B_max KB) + sklearn ONNX check
    # ------------------------------------------------------------------
    b7_path = os.path.join(run_dir, "b7_gbdt_matched.txt")
    b7_info = train_size_matched_gbdt(
        teacher=teacher,
        X_val=bundle.X_val,
        b_max_bytes=int(b_max_kb * 1024),
        artifact_path=b7_path,
    )
    b7_booster = b7_info["booster"]
    b7_val_probs = b7_booster.predict(bundle.X_val, num_threads=1)
    b7_thr = select_optimal_threshold(bundle.y_val, b7_val_probs, cost_fn=cost_fn, cost_fp=cost_fp)
    b7_val_risk = compute_risk_loss(bundle.y_val, b7_val_probs, threshold=b7_thr, cost_fn=cost_fn, cost_fp=cost_fp)
    b7_test_probs = b7_booster.predict(bundle.X_test, num_threads=1)
    b7_lat = _measure_gbdt_booster_latency(b7_booster, bundle.X_test[0], n_warmup=n_warmup, n_iterations=n_iterations)
    b7_metrics = evaluate_model_comprehensive(
        y_true=bundle.y_test,
        y_prob=b7_test_probs,
        size_bytes=b7_info["size_bytes"],
        latency_stats=b7_lat,
        baseline_roc_auc=teacher_roc,
        threshold=b7_thr,
        model_name=f"B7: Size-Matched LightGBM ({b7_info['n_trees']} trees)",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        parameter_count=b7_info["n_trees"],
        nonzero_count=b7_info["n_trees"],
    ).to_dict()
    b7_feas, b7_viol = check_constraints(
        l_risk_candidate=b7_val_risk,
        l_risk_teacher=b0_val_risk,
        size_kb=b7_metrics["model_size_kb"],
        peak_memory_mb=b7_metrics["peak_memory_mb"],
        t95_ms=b7_metrics["latency_p95_ms"],
        epsilon=constraints.epsilon,
        b_max_kb=constraints.b_max_kb,
        m_max_mb=constraints.m_max_mb,
        t_max_ms=constraints.t_max_ms,
    )
    records.append({
        "dataset_id": dataset_id,
        "seed": seed,
        "method": "B7",
        "n_trees": b7_info["n_trees"],
        "total_teacher_trees": b7_info["total_teacher_trees"],
        "feasible": b7_feas,
        "constraint_violations": b7_viol,
        "runtime": "lightgbm",
        "metrics": b7_metrics,
    })

    # B7 ONNX tree-runtime sensitivity check (sklearn GradientBoostingClassifier -> skl2onnx)
    gb_sk = GradientBoostingClassifier(n_estimators=max(2, min(b7_info["n_trees"], 12)), max_depth=3, random_state=seed)
    gb_sk.fit(bundle.X_train, bundle.y_train)
    b7_onnx_path = os.path.join(run_dir, "b7_sklearn_gbdt.onnx")
    onx_gb = to_onnx(gb_sk, bundle.X_train[:1].astype(np.float32), target_opset=14)
    with open(b7_onnx_path, "wb") as f:
        f.write(onx_gb.SerializeToString())
    _, gb_val_p = QuantizationEngine.predict_onnx(b7_onnx_path, bundle.X_val)
    gb_thr = select_optimal_threshold(bundle.y_val, gb_val_p, cost_fn=cost_fn, cost_fp=cost_fp)
    b7_onnx_metrics = _eval_onnx_on_test(
        onnx_path=b7_onnx_path,
        bundle=bundle,
        val_threshold=gb_thr,
        baseline_roc_auc=teacher_roc,
        model_name="B7-ONNX: Sklearn GBDT (ONNX Runtime Sensitivity)",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        n_warmup=n_warmup,
        n_iterations=n_iterations,
    )
    records.append({
        "dataset_id": dataset_id,
        "seed": seed,
        "method": "B7_ONNX",
        "feasible": b7_onnx_metrics["model_size_kb"] <= constraints.b_max_kb,
        "runtime": "onnxruntime",
        "metrics": b7_onnx_metrics,
    })

    # ------------------------------------------------------------------
    # B8: Logistic Regression exported to ONNX Runtime
    # ------------------------------------------------------------------
    lr_clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced" if cost_fn >= 5.0 else None,
        random_state=seed,
    )
    lr_clf.fit(bundle.X_train, bundle.y_train)
    b8_onnx_path = os.path.join(run_dir, "b8_logreg.onnx")
    onx_lr = to_onnx(lr_clf, bundle.X_train[:1].astype(np.float32), target_opset=14)
    with open(b8_onnx_path, "wb") as f:
        f.write(onx_lr.SerializeToString())
    _, lr_val_p = QuantizationEngine.predict_onnx(b8_onnx_path, bundle.X_val)
    lr_thr = select_optimal_threshold(bundle.y_val, lr_val_p, cost_fn=cost_fn, cost_fp=cost_fp)
    lr_val_risk = compute_risk_loss(bundle.y_val, lr_val_p, threshold=lr_thr, cost_fn=cost_fn, cost_fp=cost_fp)
    b8_metrics = _eval_onnx_on_test(
        onnx_path=b8_onnx_path,
        bundle=bundle,
        val_threshold=lr_thr,
        baseline_roc_auc=teacher_roc,
        model_name="B8: Logistic Regression (ONNX)",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        param_count=in_features + 1,
        nonzero_count=in_features + 1,
        n_warmup=n_warmup,
        n_iterations=n_iterations,
    )
    b8_feas, b8_viol = check_constraints(
        l_risk_candidate=lr_val_risk,
        l_risk_teacher=b0_val_risk,
        size_kb=b8_metrics["model_size_kb"],
        peak_memory_mb=b8_metrics["peak_memory_mb"],
        t95_ms=b8_metrics["latency_p95_ms"],
        epsilon=constraints.epsilon,
        b_max_kb=constraints.b_max_kb,
        m_max_mb=constraints.m_max_mb,
        t_max_ms=constraints.t_max_ms,
    )
    records.append({
        "dataset_id": dataset_id,
        "seed": seed,
        "method": "B8",
        "feasible": b8_feas,
        "constraint_violations": b8_viol,
        "runtime": "onnxruntime",
        "metrics": b8_metrics,
    })

    # ------------------------------------------------------------------
    # P (TinyAI Validation-Driven Scheduler) & B9 (Random Feasible)
    # ------------------------------------------------------------------
    grid = ValidationDrivenScheduler.build_candidate_grid(compact=compact_grid, include_static_quant=True)
    sched_dir = os.path.join(run_dir, "scheduler_grid")
    sched_res = ValidationDrivenScheduler.select_configuration(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        teacher_train_logits=teacher_train_logits,
        teacher_val_l_risk=b0_val_risk,
        constraints=constraints,
        output_dir=sched_dir,
        profile=profile,
        candidate_grid=grid,
        student_hidden_dims=(32, 16),
        stage_epochs=stage_epochs,
        fine_tune_epochs=fine_tune_epochs,
        n_latency_warmup=max(10, n_warmup // 2),
        n_latency_iters=max(50, n_iterations // 5),
        random_seed=seed,
    )

    if sched_res.feasible and sched_res.selected is not None:
        sel = sched_res.selected
        p_metrics = _eval_onnx_on_test(
            onnx_path=sel.onnx_path,
            bundle=bundle,
            val_threshold=sel.val_threshold,
            baseline_roc_auc=teacher_roc,
            model_name=f"P: TinyAI Scheduler ({'->'.join(sel.config.stage_order)})",
            cost_fn=cost_fn,
            cost_fp=cost_fp,
            param_count=sel.parameter_count,
            nonzero_count=sel.nonzero_count,
            n_warmup=n_warmup,
            n_iterations=n_iterations,
        )
        records.append({
            "dataset_id": dataset_id,
            "seed": seed,
            "method": "P",
            "feasible": True,
            "selected_config": sel.config.to_dict(),
            "objective_j": sel.objective_j,
            "n_feasible": sched_res.n_feasible,
            "n_total": sched_res.n_total,
            "runtime": "onnxruntime",
            "onnx_path": sel.onnx_path,
            "metrics": p_metrics,
        })

        rand_sel = sched_res.random_feasible
        b9_metrics = _eval_onnx_on_test(
            onnx_path=rand_sel.onnx_path,
            bundle=bundle,
            val_threshold=rand_sel.val_threshold,
            baseline_roc_auc=teacher_roc,
            model_name="B9: Random Feasible Candidate",
            cost_fn=cost_fn,
            cost_fp=cost_fp,
            param_count=rand_sel.parameter_count,
            nonzero_count=rand_sel.nonzero_count,
            n_warmup=n_warmup,
            n_iterations=n_iterations,
        )
        records.append({
            "dataset_id": dataset_id,
            "seed": seed,
            "method": "B9",
            "feasible": True,
            "selected_config": rand_sel.config.to_dict(),
            "objective_j": rand_sel.objective_j,
            "runtime": "onnxruntime",
            "metrics": b9_metrics,
        })
    else:
        # Explicitly report infeasibility without relaxing constraints
        records.append({
            "dataset_id": dataset_id,
            "seed": seed,
            "method": "P",
            "feasible": False,
            "infeasibility_reasons": sched_res.infeasibility_reasons,
            "n_feasible": 0,
            "n_total": sched_res.n_total,
            "runtime": "onnxruntime",
            "metrics": None,
        })
        records.append({
            "dataset_id": dataset_id,
            "seed": seed,
            "method": "B9",
            "feasible": False,
            "infeasibility_reasons": sched_res.infeasibility_reasons,
            "runtime": "onnxruntime",
            "metrics": None,
        })

    # Sensitivity sweeps on validation set (risk ratio & resource budgets)
    sensitivity = _compute_validation_sensitivities(
        sched_res=sched_res,
        bundle=bundle,
        teacher_val_probs=b0_val_probs,
        base_constraints=constraints,
    )

    return {
        "dataset_id": dataset_id,
        "seed": seed,
        "profile": profile.to_dict(),
        "data_metadata": bundle.metadata,
        "records": records,
        "scheduler_grid_summary": sched_res.to_dict(),
        "sensitivity": sensitivity,
    }


def _compute_validation_sensitivities(
    sched_res: Any,
    bundle: DatasetBundle,
    teacher_val_probs: np.ndarray,
    base_constraints: SchedulerConstraints,
) -> Dict[str, Any]:
    """
    Computes Section V-F Risk Sensitivity (varying C_FN/C_FP) and Resource Sensitivity
    (varying B_max and t_max) over the pre-evaluated candidate set without test leakage.
    """
    all_cands = sched_res.all_candidates
    if not all_cands:
        return {}

    # Cache validation probabilities per candidate
    cand_val_probs = {}
    for c in all_cands:
        _, vp = QuantizationEngine.predict_onnx(c.onnx_path, bundle.X_val)
        cand_val_probs[c.config.candidate_id] = np.clip(vp, 1e-7, 1.0 - 1e-7)

    risk_ratios = [1.0, 5.0, 10.0, 25.0, 50.0]
    risk_sensitivity = []
    for ratio in risk_ratios:
        t_thr = select_optimal_threshold(bundle.y_val, teacher_val_probs, cost_fn=ratio, cost_fp=1.0)
        t_risk = compute_risk_loss(bundle.y_val, teacher_val_probs, threshold=t_thr, cost_fn=ratio, cost_fp=1.0)
        best_c = None
        best_j = float("inf")
        n_feas = 0
        for c in all_cands:
            vp = cand_val_probs[c.config.candidate_id]
            c_thr = select_optimal_threshold(bundle.y_val, vp, cost_fn=ratio, cost_fp=1.0)
            c_risk = compute_risk_loss(bundle.y_val, vp, threshold=c_thr, cost_fn=ratio, cost_fp=1.0)
            feas, _ = check_constraints(
                c_risk, t_risk, c.size_kb, c.peak_memory_mb, c.t95_ms,
                epsilon=max(base_constraints.epsilon, 0.05 * ratio),
                b_max_kb=base_constraints.b_max_kb,
                m_max_mb=base_constraints.m_max_mb,
                t_max_ms=base_constraints.t_max_ms,
            )
            if feas:
                n_feas += 1
                j_val = compute_objective_j(c.val_log_loss, c_risk, c.size_kb, c.t95_ms)
                if j_val < best_j:
                    best_j = j_val
                    best_c = c
        risk_sensitivity.append({
            "cost_fn_ratio": ratio,
            "n_feasible": n_feas,
            "selected_candidate": best_c.config.candidate_id if best_c else None,
            "selected_stage_order": best_c.config.stage_order if best_c else None,
            "selected_pruning_ratio": best_c.config.pruning_ratio if best_c else None,
        })

    budget_grid = [
        {"b_max_kb": 4.0, "t_max_ms": 0.5},
        {"b_max_kb": 5.5, "t_max_ms": 0.5},
        {"b_max_kb": 8.0, "t_max_ms": 1.0},
        {"b_max_kb": 12.0, "t_max_ms": 5.0},
    ]
    resource_sensitivity = []
    t_thr0 = select_optimal_threshold(bundle.y_val, teacher_val_probs, cost_fn=base_constraints.cost_fn, cost_fp=1.0)
    t_risk0 = compute_risk_loss(bundle.y_val, teacher_val_probs, threshold=t_thr0, cost_fn=base_constraints.cost_fn, cost_fp=1.0)
    for bdg in budget_grid:
        feas_list = [
            c for c in all_cands
            if check_constraints(
                c.val_l_risk, t_risk0, c.size_kb, c.peak_memory_mb, c.t95_ms,
                epsilon=base_constraints.epsilon,
                b_max_kb=bdg["b_max_kb"],
                m_max_mb=base_constraints.m_max_mb,
                t_max_ms=bdg["t_max_ms"],
            )[0]
        ]
        chosen = min(feas_list, key=lambda x: (x.objective_j, x.t95_ms, x.size_bytes)) if feas_list else None
        resource_sensitivity.append({
            "b_max_kb": bdg["b_max_kb"],
            "t_max_ms": bdg["t_max_ms"],
            "n_feasible": len(feas_list),
            "feasible": chosen is not None,
            "selected_candidate": chosen.config.candidate_id if chosen else None,
            "selected_size_kb": chosen.size_kb if chosen else None,
        })

    return {
        "risk_sensitivity": risk_sensitivity,
        "resource_sensitivity": resource_sensitivity,
    }


def run_full_experiment_suite(
    results_dir: str,
    datasets: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    n_samples: int = 4000,
    b_max_kb: float = 12.0,
    stage_epochs: int = 12,
    fine_tune_epochs: int = 4,
    n_warmup: int = 50,
    n_iterations: int = 500,
    compact_grid: bool = True,
) -> Dict[str, Any]:
    """
    Runs the complete multi-dataset, multi-seed experiment suite, computes statistical tests,
    evaluates pre-declared hypotheses H1 and H2, and writes all auditable outputs.
    """
    datasets = datasets or DEFAULT_DATASETS
    seeds = seeds or DEFAULT_SEEDS
    os.makedirs(results_dir, exist_ok=True)
    models_dir = os.path.join(results_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    raw_jsonl_path = os.path.join(results_dir, "raw_runs.jsonl")
    all_seed_outputs: Dict[str, List[Dict[str, Any]]] = {ds: [] for ds in datasets}

    with open(raw_jsonl_path, "w", encoding="utf-8") as jf:
        for ds in datasets:
            for seed in seeds:
                print(f"[TinyAI Harness] Dataset={ds} | Seed={seed}")
                out = run_single_dataset_seed(
                    dataset_id=ds,
                    seed=seed,
                    output_dir=results_dir,
                    n_samples=n_samples,
                    b_max_kb=b_max_kb,
                    stage_epochs=stage_epochs,
                    fine_tune_epochs=fine_tune_epochs,
                    n_warmup=n_warmup,
                    n_iterations=n_iterations,
                    compact_grid=compact_grid,
                )
                all_seed_outputs[ds].append(out)
                for rec in out["records"]:
                    log_rec = {k: v for k, v in rec.items() if k != "all_permutations"}
                    jf.write(json.dumps(log_rec) + "\n")

                # Export canonical models from first seed for API / dual_predict compatibility
                if seed == seeds[0]:
                    _export_canonical_seed_models(ds, out, models_dir)

    # Aggregate Table V, statistical tests, and H1/H2 evaluation
    table_v: Dict[str, Dict[str, Any]] = {}
    benchmarks_compat: Dict[str, Any] = {}
    ablation_compat: Dict[str, List[Dict[str, Any]]] = {}

    methods_to_report = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B7_ONNX", "B8", "B9", "P"]
    paired_p_vs_b5_prauc: Dict[str, List[float]] = {}
    paired_b5_prauc: Dict[str, List[float]] = {}
    paired_p_vs_b7_prauc: Dict[str, List[float]] = {}
    paired_b7_prauc: Dict[str, List[float]] = {}
    paired_p_vs_b9_prauc: Dict[str, List[float]] = {}
    paired_b9_prauc: Dict[str, List[float]] = {}

    h1_checks = []
    h2_checks = []

    for ds in datasets:
        ds_runs = all_seed_outputs[ds]
        table_v[ds] = {}
        by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods_to_report}

        for run in ds_runs:
            for rec in run["records"]:
                m = rec["method"]
                if m in by_method:
                    by_method[m].append(rec)

        for m in methods_to_report:
            recs = by_method[m]
            valid_recs = [r for r in recs if r.get("metrics") is not None]
            feas_count = sum(1 for r in recs if r.get("feasible", False))
            if valid_recs:
                table_v[ds][m] = {
                    "n_runs": len(recs),
                    "n_feasible": feas_count,
                    "roc_auc": summarize_across_seeds([r["metrics"]["roc_auc"] for r in valid_recs]),
                    "pr_auc": summarize_across_seeds([r["metrics"]["pr_auc"] for r in valid_recs]),
                    "f1": summarize_across_seeds([r["metrics"]["f1"] for r in valid_recs]),
                    "brier_score": summarize_across_seeds([r["metrics"]["brier_score"] for r in valid_recs]),
                    "ece": summarize_across_seeds([r["metrics"]["expected_calibration_error"] for r in valid_recs]),
                    "l_risk": summarize_across_seeds([r["metrics"]["l_risk"] for r in valid_recs]),
                    "size_kb": summarize_across_seeds([r["metrics"]["model_size_kb"] for r in valid_recs]),
                    "p95_latency_ms": summarize_across_seeds([r["metrics"]["latency_p95_ms"] for r in valid_recs]),
                    "peak_memory_mb": summarize_across_seeds([r["metrics"]["peak_memory_mb"] for r in valid_recs]),
                }
            else:
                table_v[ds][m] = {"n_runs": len(recs), "n_feasible": 0, "infeasible_all": True}

        # Paired seed arrays for Wilcoxon tests
        p_valid = [r for r in by_method["P"] if r.get("metrics") is not None]
        b5_valid = [r for r in by_method["B5"] if r.get("metrics") is not None]
        b7_valid = [r for r in by_method["B7"] if r.get("metrics") is not None]
        b9_valid = [r for r in by_method["B9"] if r.get("metrics") is not None]

        if len(p_valid) == len(seeds) and len(b5_valid) == len(seeds):
            paired_p_vs_b5_prauc[ds] = [r["metrics"]["pr_auc"] for r in p_valid]
            paired_b5_prauc[ds] = [r["metrics"]["pr_auc"] for r in b5_valid]
        if len(p_valid) == len(seeds) and len(b7_valid) == len(seeds):
            paired_p_vs_b7_prauc[ds] = [r["metrics"]["pr_auc"] for r in p_valid]
            paired_b7_prauc[ds] = [r["metrics"]["pr_auc"] for r in b7_valid]
        if len(p_valid) == len(seeds) and len(b9_valid) == len(seeds):
            paired_p_vs_b9_prauc[ds] = [r["metrics"]["pr_auc"] for r in p_valid]
            paired_b9_prauc[ds] = [r["metrics"]["pr_auc"] for r in b9_valid]

        # Decision Rules H1 and H2 (Section II-F)
        p_feas_n = table_v[ds]["P"].get("n_feasible", 0)
        b5_feas_n = table_v[ds]["B5"].get("n_feasible", 0)
        p_pr = table_v[ds]["P"].get("pr_auc", {}).get("mean", 0.0)
        b5_pr = table_v[ds]["B5"].get("pr_auc", {}).get("mean", 0.0)
        p_sz = table_v[ds]["P"].get("size_kb", {}).get("mean", 999.0)
        b5_sz = table_v[ds]["B5"].get("size_kb", {}).get("mean", 999.0)
        p_lat = table_v[ds]["P"].get("p95_latency_ms", {}).get("mean", 999.0)
        b5_lat = table_v[ds]["B5"].get("p95_latency_ms", {}).get("mean", 999.0)

        h1_ok = (p_feas_n >= b5_feas_n) and (
            (p_pr >= b5_pr - 0.005) or (p_sz < b5_sz or p_lat < b5_lat)
        )
        h1_checks.append({"dataset": ds, "supported": h1_ok, "p_pr_auc": p_pr, "b5_pr_auc": b5_pr, "p_feas": p_feas_n, "b5_feas": b5_feas_n})

        b7_pr = table_v[ds]["B7"].get("pr_auc", {}).get("mean", 0.0)
        b7_sz = table_v[ds]["B7"].get("size_kb", {}).get("mean", 999.0)
        b7_lat = table_v[ds]["B7"].get("p95_latency_ms", {}).get("mean", 999.0)
        b7_dominates_p = (b7_pr >= p_pr and b7_sz <= p_sz and b7_lat <= p_lat) and (
            b7_pr > p_pr or b7_sz < p_sz or b7_lat < p_lat
        )
        h2_checks.append({"dataset": ds, "supported": not b7_dominates_p, "b7_dominates_p": b7_dominates_p, "p_pr_auc": p_pr, "b7_pr_auc": b7_pr})

        # Build backwards-compatible benchmarks.json entry from REAL measured seed-0 / mean stats
        first_run = ds_runs[0]
        rec_by_m = {r["method"]: r for r in first_run["records"]}
        b0_m = rec_by_m["B0"]["metrics"]
        p_or_b5 = rec_by_m["P"] if rec_by_m["P"].get("metrics") else rec_by_m["B5"]
        s_m = p_or_b5["metrics"]
        profile_d = first_run["profile"]
        schedule_d = DomainAwareScheduler.recommend_plan(
            DatasetProfiler.profile(
                load_benchmark_dataset(ds, n_samples=n_samples, random_state=seeds[0]).X_train,
                load_benchmark_dataset(ds, n_samples=n_samples, random_state=seeds[0]).y_train,
                cost_asymmetry=profile_d["cost_asymmetry"],
                dataset_name=profile_d["dataset_name"],
            )
        ).to_dict()
        if "selected_config" in p_or_b5:
            schedule_d["stage_order"] = p_or_b5["selected_config"]["stage_order"]
            schedule_d["pruning_ratio"] = p_or_b5["selected_config"]["pruning_ratio"]
            schedule_d["quantization_type"] = p_or_b5["selected_config"]["quantization_mode"]
            schedule_d["distillation_temperature"] = p_or_b5["selected_config"]["distillation_temperature"]
            schedule_d["distillation_alpha"] = p_or_b5["selected_config"]["distillation_alpha"]

        benchmarks_compat[ds] = {
            "dataset_name": profile_d["dataset_name"],
            "description": f"Leakage-free benchmark ({first_run['data_metadata']['data_source']}); evaluated over {len(seeds)} seeds.",
            "profile": profile_d,
            "schedule": schedule_d,
            "teacher": b0_m,
            "student": s_m,
            "size_reduction_x": round(b0_m["model_size_kb"] / max(s_m["model_size_kb"], 0.1), 2),
            "speedup_x": round(b0_m["latency_mean_ms"] / max(s_m["latency_mean_ms"], 0.001), 2),
            "accuracy_retained_pct": round(100.0 - s_m["accuracy_gap_pct"], 2),
            "is_demo_data": False,
            "verified_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "multi_seed_summary": table_v[ds],
        }

        # Real measured ablation entries (NO synthetic offsets)
        ab_rows = []
        ab_map = [
            ("B0", "B0: Full Teacher (LightGBM)"),
            ("B1", "B1: Student FP32 (No KD)"),
            ("B2", "B2: Distillation Only (FP32)"),
            ("B3", "B3: Structured Pruning Only (FP32)"),
            ("B4", "B4: INT8 Quantization Only"),
            ("B5", "B5: Fixed Combined Pipeline"),
            ("B7", "B7: Size-Matched GBDT"),
            ("B8", "B8: Logistic Regression (ONNX)"),
            ("B9", "B9: Random Feasible Candidate"),
            ("P", "P: TinyAI Validation-Driven Scheduler"),
        ]
        for mid, mlabel in ab_map:
            m_stat = table_v[ds][mid]
            if m_stat.get("infeasible_all"):
                continue
            t_roc = table_v[ds]["B0"]["roc_auc"]["mean"]
            m_roc = m_stat["roc_auc"]["mean"]
            ret_pct = round((m_roc / max(t_roc, 1e-6)) * 100.0, 2)
            ab_rows.append({
                "method": mlabel,
                "size_kb": m_stat["size_kb"]["mean"],
                "latency_ms": m_stat["p95_latency_ms"]["mean"],
                "roc_auc": m_roc,
                "pr_auc": m_stat["pr_auc"]["mean"],
                "l_risk": m_stat["l_risk"]["mean"],
                "ece": m_stat["ece"]["mean"],
                "retention_pct": ret_pct,
                "within_tolerance": (100.0 - ret_pct) <= 2.0,
            })
        ablation_compat[ds] = ab_rows

    wilcoxon_tests = {
        "P_vs_B5_pr_auc": paired_wilcoxon_holm(paired_p_vs_b5_prauc, paired_b5_prauc, higher_is_better=True) if paired_p_vs_b5_prauc else {},
        "P_vs_B7_pr_auc": paired_wilcoxon_holm(paired_p_vs_b7_prauc, paired_b7_prauc, higher_is_better=True) if paired_p_vs_b7_prauc else {},
        "P_vs_B9_pr_auc": paired_wilcoxon_holm(paired_p_vs_b9_prauc, paired_b9_prauc, higher_is_better=True) if paired_p_vs_b9_prauc else {},
    }

    # Stage-order ablation (all 6 permutations averaged across seeds)
    stage_order_ablation: Dict[str, List[Dict[str, Any]]] = {}
    for ds in datasets:
        ds_runs = all_seed_outputs[ds]
        perm_buckets: Dict[str, List[Dict[str, Any]]] = {}
        for run in ds_runs:
            b6_rec = [r for r in run["records"] if r["method"] == "B6"][0]
            for pr in b6_rec["all_permutations"]:
                key = " -> ".join(pr["permutation"])
                perm_buckets.setdefault(key, []).append(pr)
        stage_order_ablation[ds] = [
            {
                "stage_order": key,
                "n_runs": len(vals),
                "n_feasible": sum(1 for v in vals if v["feasible"]),
                "pr_auc": summarize_across_seeds([v["metrics"]["pr_auc"] for v in vals]),
                "roc_auc": summarize_across_seeds([v["metrics"]["roc_auc"] for v in vals]),
                "l_risk": summarize_across_seeds([v["metrics"]["l_risk"] for v in vals]),
                "size_kb": summarize_across_seeds([v["metrics"]["model_size_kb"] for v in vals]),
                "p95_latency_ms": summarize_across_seeds([v["metrics"]["latency_p95_ms"] for v in vals]),
            }
            for key, vals in perm_buckets.items()
        ]

    paper_report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": seeds,
        "datasets": datasets,
        "constraints": {"b_max_kb": b_max_kb, "stage_epochs": stage_epochs, "fine_tune_epochs": fine_tune_epochs},
        "hardware_environment": _get_hardware_metadata(),
        "table_v": table_v,
        "statistical_tests": wilcoxon_tests,
        "decision_rules": {"H1": h1_checks, "H2": h2_checks},
        "stage_order_ablation": stage_order_ablation,
        "sensitivities": {ds: all_seed_outputs[ds][0]["sensitivity"] for ds in datasets},
    }

    with open(os.path.join(results_dir, "benchmarks.json"), "w", encoding="utf-8") as f:
        json.dump(benchmarks_compat, f, indent=2)
    with open(os.path.join(results_dir, "ablation.json"), "w", encoding="utf-8") as f:
        json.dump(ablation_compat, f, indent=2)
    with open(os.path.join(results_dir, "paper_experiments.json"), "w", encoding="utf-8") as f:
        json.dump(paper_report, f, indent=2)

    _write_markdown_table_v(os.path.join(results_dir, "table_v.md"), paper_report)
    return paper_report


def _export_canonical_seed_models(dataset_id: str, seed_output: Dict[str, Any], models_dir: str) -> None:
    """Exports canonical ONNX student & teacher reference artifacts for API endpoints."""
    import shutil
    rec_by_m = {r["method"]: r for r in seed_output["records"]}
    p_rec = rec_by_m.get("P") if rec_by_m.get("P", {}).get("metrics") else rec_by_m.get("B5")
    if p_rec and p_rec.get("onnx_path") and os.path.exists(p_rec["onnx_path"]):
        shutil.copy2(p_rec["onnx_path"], os.path.join(models_dir, f"{dataset_id}_student_int8.onnx"))
    b2_rec = rec_by_m.get("B2")
    if b2_rec and b2_rec.get("onnx_path") and os.path.exists(b2_rec["onnx_path"]):
        shutil.copy2(b2_rec["onnx_path"], os.path.join(models_dir, f"{dataset_id}_student_fp32.onnx"))


def _write_markdown_table_v(path: str, report: Dict[str, Any]) -> None:
    lines = [
        "# TinyAI Table V — Empirical Results (Generated from Measured Runs)",
        "",
        f"Generated: {report['generated_at']} | Seeds: {report['seeds']}",
        "",
        "| Dataset | Method | ROC-AUC | PR-AUC | F1 | Brier / ECE | Size (KB) | p95 Latency (ms) | Feasible |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for ds, methods in report["table_v"].items():
        for m, st in methods.items():
            if st.get("infeasible_all"):
                lines.append(f"| {ds} | {m} | INFEASIBLE | — | — | — | — | — | 0/{st['n_runs']} |")
            else:
                lines.append(
                    f"| {ds} | {m} "
                    f"| {st['roc_auc']['mean']:.4f} ± {st['roc_auc']['std']:.4f} "
                    f"| {st['pr_auc']['mean']:.4f} ± {st['pr_auc']['std']:.4f} "
                    f"| {st['f1']['mean']:.4f} ± {st['f1']['std']:.4f} "
                    f"| {st['brier_score']['mean']:.4f} / {st['ece']['mean']:.4f} "
                    f"| {st['size_kb']['mean']:.2f} "
                    f"| {st['p95_latency_ms']['mean']:.4f} "
                    f"| {st['n_feasible']}/{st['n_runs']} |"
                )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

