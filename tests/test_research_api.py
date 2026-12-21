"""
End-to-End Integration Tests for the TinyAI Interactive Research Workflow APIs.
Tests all 6 core modules:
1. Dataset split & leakage-free setup + GBDT Teacher & Distilled Student training
2. Compression Studio (physical structured pruning, INT8 quantization, param counts)
3. All 6 Stage-Order Permutations execution
4. Risk-Aware Validation-Driven Scheduler (feasible selection + explicit infeasibility)
5. Paper Baselines B0-B9 & P comparison
6. Model Export, ONNX verification, Desktop CPU benchmark + Raspberry Pi pending status
7. Persisted Experiment History
"""

import pytest
from starlette.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_complete_research_workflow_end_to_end():
    # 1a. Initialize Dataset
    ds_res = client.post("/api/v1/research/dataset", json={
        "dataset_id": "bank_marketing",
        "source_type": "benchmark",
        "n_samples": 400,
        "random_seed": 42,
        "cost_fn": 2.0,
        "cost_fp": 1.0,
    })
    assert ds_res.status_code == 200
    ds_data = ds_res.json()
    session_id = ds_data["session_id"]
    assert ds_data["dataset"]["n_train"] == 280
    assert ds_data["dataset"]["n_val"] == 60
    assert ds_data["dataset"]["n_test"] == 60
    assert ds_data["dataset"]["metadata"]["leakage_free"] is True

    # 1b. Train GBDT Teacher + Supervised Student + Distilled Student
    tr_res = client.post("/api/v1/research/train", json={
        "session_id": session_id,
        "teacher_type": "lightgbm",
        "n_estimators": 25,
        "max_depth": 4,
        "temperature": 3.0,
        "distillation_weight": 0.65,
        "student_epochs": 4,
    })
    assert tr_res.status_code == 200
    tr_data = tr_res.json()
    assert tr_data["training"]["teacher"]["n_trees"] >= 1
    assert tr_data["training"]["student_distilled"]["metrics"]["roc_auc"] > 0

    # 2. Compression Studio (Physical Structured Pruning + Dynamic INT8)
    comp_res = client.post("/api/v1/research/compress", json={
        "session_id": session_id,
        "stage_order": ["distillation", "pruning", "quantization"],
        "pruning_type": "structured_neurons",
        "pruning_ratio": 0.25,
        "quantization_mode": "dynamic",
        "temperature": 3.0,
        "distillation_weight": 0.65,
        "stage_epochs": 3,
        "fine_tune_epochs": 2,
    })
    assert comp_res.status_code == 200
    comp_data = comp_res.json()["compression"]
    assert comp_data["export_success"] is True
    assert comp_data["retained_hidden_dims"] == [24, 12]
    assert comp_data["parameter_count"] == comp_data["nonzero_count"]
    assert comp_data["operator_report"]["has_int8_ops"] is True

    # 3. Six Stage-Order Permutations
    so_res = client.post("/api/v1/research/stage-orders", json={
        "session_id": session_id,
        "pruning_ratio": 0.25,
        "quantization_mode": "dynamic",
        "temperature": 3.0,
        "distillation_weight": 0.65,
        "stage_epochs": 2,
        "fine_tune_epochs": 1,
    })
    assert so_res.status_code == 200
    so_results = so_res.json()["stage_orders"]["results"]
    assert len(so_results) == 6
    assert all(r["status"] == "COMPLETED" for r in so_results)

    # 4a. Scheduler Infeasibility Check (impossible B_max = 0.1 KB)
    infeas_res = client.post("/api/v1/research/scheduler", json={
        "session_id": session_id,
        "cost_fp": 1.0,
        "cost_fn": 2.0,
        "b_max_kb": 0.1,
        "t_max_ms": 5.0,
        "m_max_mb": 512.0,
        "epsilon_risk": 1.0,
        "compact_grid": True,
        "stage_epochs": 2,
        "fine_tune_epochs": 1,
    })
    assert infeas_res.status_code == 200
    assert infeas_res.json()["scheduler"]["feasible"] is False
    assert infeas_res.json()["scheduler"]["selected"] is None

    # 4b. Scheduler Feasible Selection
    sched_res = client.post("/api/v1/research/scheduler", json={
        "session_id": session_id,
        "cost_fp": 1.0,
        "cost_fn": 2.0,
        "b_max_kb": 20.0,
        "t_max_ms": 10.0,
        "m_max_mb": 2048.0,
        "epsilon_risk": 1.5,
        "compact_grid": True,
        "stage_epochs": 2,
        "fine_tune_epochs": 1,
    })
    assert sched_res.status_code == 200
    sched_data = sched_res.json()["scheduler"]
    assert sched_data["feasible"] is True
    assert sched_data["selected"] is not None
    assert sched_data["test_evaluation"]["roc_auc"] > 0

    # 5. Baselines Comparison B0-B9 & P
    base_res = client.post("/api/v1/research/baselines", json={
        "session_id": session_id,
        "b_max_kb": 20.0,
        "t_max_ms": 10.0,
        "m_max_mb": 2048.0,
        "epsilon_risk": 1.5,
        "stage_epochs": 2,
        "fine_tune_epochs": 1,
    })
    assert base_res.status_code == 200
    methods = {r["method"] for r in base_res.json()["baselines"]["rows"]}
    for expected in ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "P"]:
        assert expected in methods

    # 6. Export & Desktop CPU Benchmark (plus honest Raspberry Pi pending status)
    bench_res = client.post("/api/v1/research/benchmark", json={
        "session_id": session_id,
        "artifact_key": "selected",
        "n_warmup": 5,
        "n_iterations": 25,
    })
    assert bench_res.status_code == 200
    bench_data = bench_res.json()["benchmark"]
    assert bench_data["onnx_load_verified"] is True
    assert bench_data["desktop_cpu_benchmark"]["p95_ms"] > 0
    assert bench_data["raspberry_pi"]["status"] == "PENDING_PHYSICAL_HARDWARE"

    # Download exported package ZIP & RPi runner script
    zip_dl = client.get(bench_data["downloads"]["package_zip_url"])
    assert zip_dl.status_code == 200
    assert zip_dl.headers["content-type"] == "application/zip"

    rpi_script = client.get("/api/v1/research/benchmark/rpi-script?n_features=16")
    assert rpi_script.status_code == 200

    # 7. Experiment History
    hist_res = client.get("/api/v1/research/history")
    assert hist_res.status_code == 200
    assert any(s["session_id"] == session_id for s in hist_res.json()["sessions"])
