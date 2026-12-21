"""
Interactive Research Workflow API Router for TinyAI.

Exposes the complete frozen research methodology as stateful, persisted API endpoints:
1. Dataset selection/upload, validation, and leakage-free train/val/test splitting
2. GBDT Teacher + Compact MLP Student + Knowledge Distillation (T, lambda)
3. Compression Studio (KD, physical Structured Pruning, Dynamic/Static INT8)
4. Six Stage-Order Permutation Experiment Runner
5. Risk-Aware Validation-Driven Scheduler (C_FP, C_FN, B_max, t_max, M_max, epsilon)
6. Paper Baselines B0-B9 & P Comparison
7. Model Export, ONNX Load Verification, Desktop CPU Benchmark (RSS, p50/p95),
   and Physical Raspberry Pi Benchmark Status/Upload (no simulated Pi numbers)
8. Persisted Experiment History
"""

import json
import os
import platform
import time
import uuid
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score

from backend.config import settings
from backend.security import compute_file_sha256, safe_join
from pipeline.compression_runner import execute_student_pipeline
from pipeline.data_manager import DatasetManager, PreprocessorSchema
from pipeline.datasets import DatasetBundle, build_dataset_provenance, load_benchmark_dataset
from pipeline.distillation import DistillationEngine
from pipeline.evaluation import (
    compute_risk_loss,
    evaluate_model_comprehensive,
    select_optimal_threshold,
)
from pipeline.experiment_harness import run_single_dataset_seed
from pipeline.packager import ModelPackager
from pipeline.profiler import DatasetProfiler
from pipeline.pruning import calculate_model_sparsity
from pipeline.quantization import QuantizationEngine
from pipeline.registry import ExperimentRecord, RegisteredModel, registry
from pipeline.scheduler import (
    ALL_STAGE_PERMUTATIONS,
    CandidateConfig,
    SchedulerConstraints,
    ValidationDrivenScheduler,
)
from pipeline.teacher import TeacherPipeline, prob_to_two_class_logits


router = APIRouter(prefix="/api/v1/research", tags=["Research Workflow"])

paper_router = APIRouter(prefix="/api/v1", tags=["Paper Summary"])

_LOCK = threading.RLock()
_SESSIONS_FILE = safe_join(settings.RESULTS_DIR, "research_sessions.json")
_WORKSPACES: Dict[str, Dict[str, Any]] = {}


def _load_sessions() -> Dict[str, Dict[str, Any]]:
    with _LOCK:
        if os.path.exists(_SESSIONS_FILE):
            try:
                with open(_SESSIONS_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}


def _save_session(session_id: str, data: Dict[str, Any]) -> None:
    with _LOCK:
        all_sessions = _load_sessions()
        all_sessions[session_id] = data
        with open(_SESSIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(all_sessions, f, indent=2)


def _get_session_or_404(session_id: str) -> Dict[str, Any]:
    sessions = _load_sessions()
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail=f"Research session '{session_id}' not found.")
    return sessions[session_id]


def _build_bundle_from_upload(
    dataset_id: str,
    random_seed: int,
    test_size: float,
    val_size: float,
    cost_fn: float,
    target_column: Optional[str] = None,
) -> DatasetBundle:
    upload_path = safe_join(settings.UPLOADS_DIR, f"{dataset_id}.csv")
    if not os.path.exists(upload_path):
        raise HTTPException(status_code=404, detail=f"Uploaded dataset '{dataset_id}' not found.")
    df = pd.read_csv(upload_path)
    processed = DatasetManager.prepare_dataset(
        df=df,
        target_column=target_column,
        task_type="classification",
        test_size=test_size,
        val_size=val_size,
        random_seed=random_seed,
        cost_asymmetry=cost_fn,
        dataset_name=dataset_id,
        dataset_id=dataset_id,
    )
    if len(np.unique(processed.y_train)) < 2:
        raise HTTPException(status_code=400, detail="Target column must contain at least 2 classes for binary classification.")
    num_idx = [processed.feature_names.index(c) for c in processed.numerical_cols]
    cat_idx = [processed.feature_names.index(c) for c in processed.categorical_cols]
    return DatasetBundle(
        name=processed.dataset_name,
        description=f"Uploaded CSV dataset ({dataset_id})",
        feature_names=processed.feature_names,
        target_name=processed.target_column,
        X_train=processed.X_train,
        X_val=processed.X_val,
        X_test=processed.X_test,
        y_train=processed.y_train,
        y_val=processed.y_val,
        y_test=processed.y_test,
        categorical_indices=cat_idx,
        numerical_indices=num_idx,
        cost_fn_ratio=cost_fn,
        metadata={
            "data_source": "uploaded_csv",
            "fingerprint": processed.fingerprint,
            "split_strategy": f"stratified_{int((1-test_size-val_size)*100)}_{int(val_size*100)}_{int(test_size*100)}",
            "random_seed": random_seed,
            "leakage_free": True,
            "preprocessor": processed.preprocessor.to_dict(),
        },
    )


def _get_or_rebuild_workspace(session_id: str) -> Dict[str, Any]:
    if session_id in _WORKSPACES:
        return _WORKSPACES[session_id]
    sess = _get_session_or_404(session_id)
    ds_cfg = sess["dataset"]
    if ds_cfg["source_type"] == "uploaded":
        bundle = _build_bundle_from_upload(
            dataset_id=ds_cfg["dataset_id"],
            random_seed=ds_cfg["random_seed"],
            test_size=ds_cfg["test_size"],
            val_size=ds_cfg["val_size"],
            cost_fn=ds_cfg["cost_fn"],
            target_column=ds_cfg.get("target_column"),
        )
    else:
        bundle = load_benchmark_dataset(
            ds_cfg["dataset_id"],
            n_samples=ds_cfg["n_samples"],
            random_state=ds_cfg["random_seed"],
        )
    ws: Dict[str, Any] = {
        "bundle": bundle,
        "session_dir": safe_join(settings.RESULTS_DIR, "research_runs", session_id),
    }
    os.makedirs(ws["session_dir"], exist_ok=True)
    _WORKSPACES[session_id] = ws
    return ws


def _bundle_to_preprocessor_schema(bundle: DatasetBundle) -> PreprocessorSchema:
    meta_prep = (bundle.metadata or {}).get("preprocessor")
    if isinstance(meta_prep, dict):
        return PreprocessorSchema.from_dict(meta_prep)
    return PreprocessorSchema(
        target_column=bundle.target_name,
        task_type="classification",
        feature_names=bundle.feature_names,
        numerical_cols=bundle.feature_names,
        categorical_cols=[],
        numerical_medians={f: float(np.median(bundle.X_train[:, i])) for i, f in enumerate(bundle.feature_names)},
        numerical_means={f: float(np.mean(bundle.X_train[:, i])) for i, f in enumerate(bundle.feature_names)},
        numerical_stds={f: float(max(np.std(bundle.X_train[:, i]), 1e-4)) for i, f in enumerate(bundle.feature_names)},
        categorical_categories={},
        categorical_modes={},
        class_labels=["0", "1"],
    )


# ------------------------------------------------------------------
# Request Schemas
# ------------------------------------------------------------------

class ResearchDatasetRequest(BaseModel):
    dataset_id: str = "credit_card_fraud"
    source_type: str = "benchmark"  # "benchmark" | "uploaded"
    target_column: Optional[str] = None
    n_samples: int = Field(default=3000, ge=200, le=50000)
    random_seed: int = 42
    test_size: float = Field(default=0.15, ge=0.05, le=0.40)
    val_size: float = Field(default=0.15, ge=0.05, le=0.40)
    cost_fn: float = Field(default=50.0, gt=0.0)
    cost_fp: float = Field(default=1.0, gt=0.0)


class ResearchTrainRequest(BaseModel):
    session_id: str
    teacher_type: str = "lightgbm"  # "lightgbm" | "xgboost"
    n_estimators: int = Field(default=150, ge=10, le=500)
    max_depth: int = Field(default=6, ge=2, le=12)
    student_hidden_dims: List[int] = Field(default=[32, 16])
    temperature: float = Field(default=3.0, ge=0.5, le=10.0)
    distillation_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    student_epochs: int = Field(default=12, ge=2, le=50)
    learning_rate: float = Field(default=4e-3, gt=0.0)


class ResearchCompressRequest(BaseModel):
    session_id: str
    stage_order: List[str] = Field(default=["distillation", "pruning", "quantization"])
    pruning_type: str = "structured_neurons"  # "structured_neurons" | "unstructured_magnitude"
    pruning_ratio: float = Field(default=0.35, ge=0.0, le=0.85)
    quantization_mode: str = "dynamic"  # "dynamic" | "static" | "none"
    temperature: float = Field(default=3.0, ge=0.5, le=10.0)
    distillation_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    stage_epochs: int = Field(default=10, ge=2, le=40)
    fine_tune_epochs: int = Field(default=4, ge=1, le=20)
    student_hidden_dims: List[int] = Field(default=[32, 16])


class ResearchStageOrdersRequest(BaseModel):
    session_id: str
    pruning_ratio: float = Field(default=0.35, ge=0.0, le=0.85)
    quantization_mode: str = "dynamic"  # "dynamic" | "static"
    temperature: float = Field(default=3.0, ge=0.5, le=10.0)
    distillation_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    stage_epochs: int = Field(default=8, ge=2, le=30)
    fine_tune_epochs: int = Field(default=3, ge=1, le=15)


class ResearchSchedulerRequest(BaseModel):
    session_id: str
    cost_fp: float = Field(default=1.0, gt=0.0)
    cost_fn: float = Field(default=50.0, gt=0.0)
    b_max_kb: float = Field(default=12.0, gt=0.0)
    t_max_ms: float = Field(default=5.0, gt=0.0)
    m_max_mb: float = Field(default=512.0, gt=0.0)
    epsilon_risk: float = Field(default=1.5, ge=0.0)
    compact_grid: bool = True
    stage_epochs: int = Field(default=8, ge=2, le=30)
    fine_tune_epochs: int = Field(default=3, ge=1, le=15)


class ResearchBaselinesRequest(BaseModel):
    session_id: str
    b_max_kb: float = Field(default=12.0, gt=0.0)
    t_max_ms: float = Field(default=5.0, gt=0.0)
    m_max_mb: float = Field(default=512.0, gt=0.0)
    epsilon_risk: float = Field(default=1.5, ge=0.0)
    stage_epochs: int = Field(default=8, ge=2, le=30)
    fine_tune_epochs: int = Field(default=3, ge=1, le=15)


class ResearchBenchmarkRequest(BaseModel):
    session_id: str
    artifact_key: str = "selected"  # "selected" | "compressed" | custom onnx filename
    n_warmup: int = Field(default=30, ge=5, le=200)
    n_iterations: int = Field(default=200, ge=20, le=2000)
    sample_features: Optional[List[float]] = None


class RpiBenchmarkUploadRequest(BaseModel):
    session_id: str
    device_model: str
    os_image: str
    cpu_governor: Optional[str] = None
    onnxruntime_version: str
    median_ms: float
    p95_ms: float
    peak_rss_mb: float
    model_size_bytes: int
    n_iterations: int = 500
    artifact_sha256: Optional[str] = None


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------

@router.post("/dataset")
def initialize_research_dataset(req: ResearchDatasetRequest):
    """Module 1a: Select/upload dataset, validate, and produce leakage-free train/val/test split."""
    if req.source_type == "uploaded":
        bundle = _build_bundle_from_upload(
            dataset_id=req.dataset_id,
            random_seed=req.random_seed,
            test_size=req.test_size,
            val_size=req.val_size,
            cost_fn=req.cost_fn,
            target_column=req.target_column,
        )
    else:
        bundle = load_benchmark_dataset(
            req.dataset_id,
            n_samples=req.n_samples,
            random_state=req.random_seed,
        )
        bundle.cost_fn_ratio = req.cost_fn

    profile = DatasetProfiler.profile(
        bundle.X_train,
        bundle.y_train,
        feature_names=bundle.feature_names,
        categorical_indices=bundle.categorical_indices,
        cost_asymmetry=req.cost_fn / max(req.cost_fp, 1e-6),
        dataset_name=bundle.name,
    )
    provenance = build_dataset_provenance(req.dataset_id if req.source_type == "benchmark" else "uploaded", bundle)

    session_id = f"res_{uuid.uuid4().hex[:10]}"
    session_dir = safe_join(settings.RESULTS_DIR, "research_runs", session_id)
    os.makedirs(session_dir, exist_ok=True)

    _WORKSPACES[session_id] = {
        "bundle": bundle,
        "session_dir": session_dir,
    }

    session_doc = {
        "session_id": session_id,
        "created_at": time.time(),
        "created_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "DATASET_READY",
        "dataset": {
            "dataset_id": req.dataset_id,
            "source_type": req.source_type,
            "target_column": req.target_column or bundle.target_name,
            "name": bundle.name,
            "description": bundle.description,
            "n_samples": int(len(bundle.X_train) + len(bundle.X_val) + len(bundle.X_test)),
            "n_train": int(len(bundle.X_train)),
            "n_val": int(len(bundle.X_val)),
            "n_test": int(len(bundle.X_test)),
            "n_features": int(bundle.X_train.shape[1]),
            "feature_names": bundle.feature_names,
            "random_seed": req.random_seed,
            "test_size": req.test_size,
            "val_size": req.val_size,
            "cost_fn": req.cost_fn,
            "cost_fp": req.cost_fp,
            "profile": profile.to_dict(),
            "provenance": provenance,
            "metadata": bundle.metadata,
        },
        "training": None,
        "compression": None,
        "stage_orders": None,
        "scheduler": None,
        "baselines": None,
        "benchmark": None,
        "rpi_benchmark": None,
    }
    _save_session(session_id, session_doc)
    return session_doc


@router.post("/train")
def train_teacher_and_student(req: ResearchTrainRequest):
    """Module 1b: Train GBDT teacher + compact MLP student + KL Knowledge Distillation."""
    ws = _get_or_rebuild_workspace(req.session_id)
    sess = _get_session_or_404(req.session_id)
    bundle: DatasetBundle = ws["bundle"]
    session_dir = ws["session_dir"]

    ds_cfg = sess["dataset"]
    seed = int(ds_cfg["random_seed"])
    cost_fn = float(ds_cfg["cost_fn"])
    cost_fp = float(ds_cfg["cost_fp"])
    in_features = bundle.X_train.shape[1]
    pos_weight = min(max(cost_fn / max(cost_fp, 1e-6), 1.0), 3.0)

    # 1. Train GBDT Teacher (calibrated probabilities on train/val)
    teacher = TeacherPipeline(
        in_features=in_features,
        model_type=req.teacher_type,
        random_seed=seed,
    )
    t_hist = teacher.fit(
        bundle.X_train,
        bundle.y_train,
        bundle.X_val,
        bundle.y_val,
        class_weight_ratio=1.0,
        n_estimators=req.n_estimators,
        max_depth=req.max_depth,
    )
    t_artifact_path = os.path.join(session_dir, f"teacher_{req.teacher_type}.model")
    t_size_bytes = teacher.save_native_artifact(t_artifact_path)
    t_lat = teacher.measure_native_latency(bundle.X_test[0], n_warmup=20, n_iterations=150)

    t_val_probs = teacher.predict_proba(bundle.X_val)
    t_thr = select_optimal_threshold(bundle.y_val, t_val_probs, cost_fn=cost_fn, cost_fp=cost_fp)
    t_val_risk = compute_risk_loss(bundle.y_val, t_val_probs, threshold=t_thr, cost_fn=cost_fn, cost_fp=cost_fp)
    t_test_probs = teacher.predict_proba(bundle.X_test)
    t_metrics = evaluate_model_comprehensive(
        y_true=bundle.y_test,
        y_prob=t_test_probs,
        size_bytes=t_size_bytes,
        latency_stats=t_lat,
        threshold=t_thr,
        model_name=f"B0: {req.teacher_type.upper()} Teacher",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        parameter_count=teacher.get_param_count(),
        nonzero_count=teacher.get_param_count(),
    ).to_dict()

    t_train_logits = teacher.predict_logits(bundle.X_train)
    t_two_class_sample = prob_to_two_class_logits(t_val_probs[:3]).tolist()

    # 2. Train Compact Tabular MLP Student without KD (B1 reference)
    hidden_dims = tuple(req.student_hidden_dims)
    b1_res = execute_student_pipeline(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        teacher_train_logits=None,
        stage_order=[],
        output_dir=session_dir,
        artifact_prefix="student_b1_supervised",
        in_features=in_features,
        student_hidden_dims=hidden_dims,
        pruning_ratio=0.0,
        quantization_bits=32,
        pos_weight=pos_weight,
        stage_epochs=req.student_epochs,
        lr=req.learning_rate,
        random_seed=seed,
    )
    _, b1_val_p = QuantizationEngine.predict_onnx(b1_res["effective_onnx_path"], bundle.X_val)
    b1_thr = select_optimal_threshold(bundle.y_val, b1_val_p, cost_fn=cost_fn, cost_fp=cost_fp)
    b1_lat = QuantizationEngine.measure_onnx_latency(b1_res["effective_onnx_path"], bundle.X_test[0], n_warmup=20, n_iterations=150)
    _, b1_test_p = QuantizationEngine.predict_onnx(b1_res["effective_onnx_path"], bundle.X_test)
    b1_sp = b1_res["sparsity_info"]
    b1_metrics = evaluate_model_comprehensive(
        y_true=bundle.y_test,
        y_prob=b1_test_p,
        size_bytes=b1_res["size_bytes"],
        latency_stats=b1_lat,
        baseline_roc_auc=t_metrics["roc_auc"],
        threshold=b1_thr,
        model_name="B1: Compact MLP Student (Supervised Only)",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        parameter_count=int(b1_sp["total_params"]),
        nonzero_count=int(b1_sp["nonzero_params"]),
        sparsity=float(b1_sp["global_sparsity"]),
    ).to_dict()

    # 3. Train Compact MLP Student with Knowledge Distillation (Eq. 3)
    kd_res = execute_student_pipeline(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        teacher_train_logits=t_train_logits,
        stage_order=["distillation"],
        output_dir=session_dir,
        artifact_prefix="student_b2_distilled",
        in_features=in_features,
        student_hidden_dims=hidden_dims,
        pruning_ratio=0.0,
        distillation_temperature=req.temperature,
        distillation_alpha=req.distillation_weight,
        quantization_bits=32,
        pos_weight=pos_weight,
        stage_epochs=req.student_epochs,
        lr=req.learning_rate,
        random_seed=seed,
    )
    _, kd_val_p = QuantizationEngine.predict_onnx(kd_res["effective_onnx_path"], bundle.X_val)
    kd_thr = select_optimal_threshold(bundle.y_val, kd_val_p, cost_fn=cost_fn, cost_fp=cost_fp)
    kd_lat = QuantizationEngine.measure_onnx_latency(kd_res["effective_onnx_path"], bundle.X_test[0], n_warmup=20, n_iterations=150)
    _, kd_test_p = QuantizationEngine.predict_onnx(kd_res["effective_onnx_path"], bundle.X_test)
    kd_sp = kd_res["sparsity_info"]
    kd_metrics = evaluate_model_comprehensive(
        y_true=bundle.y_test,
        y_prob=kd_test_p,
        size_bytes=kd_res["size_bytes"],
        latency_stats=kd_lat,
        baseline_roc_auc=t_metrics["roc_auc"],
        threshold=kd_thr,
        model_name="B2: Distilled Compact MLP Student (FP32)",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        parameter_count=int(kd_sp["total_params"]),
        nonzero_count=int(kd_sp["nonzero_params"]),
        sparsity=float(kd_sp["global_sparsity"]),
    ).to_dict()

    ws["teacher"] = teacher
    ws["teacher_train_logits"] = t_train_logits
    ws["teacher_val_l_risk"] = t_val_risk
    ws["teacher_roc_auc"] = t_metrics["roc_auc"]

    training_info = {
        "teacher": {
            "model_type": req.teacher_type,
            "n_trees": t_hist.get("n_trees", req.n_estimators),
            "logit_interface": teacher.logit_interface_note,
            "two_class_logit_preview": t_two_class_sample,
            "val_l_risk": t_val_risk,
            "val_threshold": t_thr,
            "metrics": t_metrics,
            "artifact_path": t_artifact_path,
        },
        "student_supervised": {
            "architecture": f"MLP({in_features} -> {' -> '.join(map(str, hidden_dims))} -> 1)",
            "hidden_dims": list(hidden_dims),
            "sparsity_info": b1_sp,
            "metrics": b1_metrics,
            "onnx_path": b1_res["effective_onnx_path"],
        },
        "student_distilled": {
            "architecture": f"MLP({in_features} -> {' -> '.join(map(str, hidden_dims))} -> 1)",
            "hidden_dims": list(hidden_dims),
            "temperature": req.temperature,
            "distillation_weight": req.distillation_weight,
            "sparsity_info": kd_sp,
            "metrics": kd_metrics,
            "onnx_path": kd_res["effective_onnx_path"],
        },
    }

    sess["training"] = training_info
    sess["status"] = "TEACHER_AND_STUDENT_TRAINED"
    _save_session(req.session_id, sess)
    return sess


def _ensure_teacher_in_workspace(ws: Dict[str, Any], sess: Dict[str, Any]) -> None:
    if "teacher_train_logits" in ws:
        return
    bundle: DatasetBundle = ws["bundle"]
    ds_cfg = sess["dataset"]
    t_cfg = (sess.get("training") or {}).get("teacher") or {}
    t_type = t_cfg.get("model_type", "lightgbm")
    teacher = TeacherPipeline(in_features=bundle.X_train.shape[1], model_type=t_type, random_seed=int(ds_cfg["random_seed"]))
    teacher.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val, class_weight_ratio=1.0, n_estimators=150, max_depth=6)
    t_val_p = teacher.predict_proba(bundle.X_val)
    t_thr = select_optimal_threshold(bundle.y_val, t_val_p, cost_fn=float(ds_cfg["cost_fn"]), cost_fp=float(ds_cfg["cost_fp"]))
    t_val_risk = compute_risk_loss(bundle.y_val, t_val_p, threshold=t_thr, cost_fn=float(ds_cfg["cost_fn"]), cost_fp=float(ds_cfg["cost_fp"]))
    t_test_p = teacher.predict_proba(bundle.X_test)
    t_roc = float(roc_auc_score(bundle.y_test, t_test_p)) if len(np.unique(bundle.y_test)) > 1 else 0.5
    ws["teacher"] = teacher
    ws["teacher_train_logits"] = teacher.predict_logits(bundle.X_train)
    ws["teacher_val_l_risk"] = t_val_risk
    ws["teacher_roc_auc"] = t_roc


@router.post("/compress")
def run_compression_studio(req: ResearchCompressRequest):
    """Module 2: Compression Studio — real KD, physical structured pruning, and INT8 quantization."""
    ws = _get_or_rebuild_workspace(req.session_id)
    sess = _get_session_or_404(req.session_id)
    _ensure_teacher_in_workspace(ws, sess)

    bundle: DatasetBundle = ws["bundle"]
    session_dir = ws["session_dir"]
    ds_cfg = sess["dataset"]
    cost_fn = float(ds_cfg["cost_fn"])
    cost_fp = float(ds_cfg["cost_fp"])
    pos_weight = min(max(cost_fn / max(cost_fp, 1e-6), 1.0), 3.0)
    seed = int(ds_cfg["random_seed"])

    quant_bits = 32 if req.quantization_mode == "none" else 8
    stage_order = [s for s in req.stage_order if s in ("distillation", "pruning", "quantization")]
    if quant_bits == 32:
        stage_order = [s for s in stage_order if s != "quantization"]

    prefix = f"studio_{uuid.uuid4().hex[:8]}"
    export_ok = False
    export_error = None
    try:
        run_out = execute_student_pipeline(
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_val=bundle.X_val,
            y_val=bundle.y_val,
            teacher_train_logits=ws["teacher_train_logits"] if "distillation" in stage_order else None,
            stage_order=stage_order,
            output_dir=session_dir,
            artifact_prefix=prefix,
            in_features=bundle.X_train.shape[1],
            student_hidden_dims=tuple(req.student_hidden_dims),
            pruning_type=req.pruning_type,
            pruning_ratio=req.pruning_ratio,
            distillation_temperature=req.temperature,
            distillation_alpha=req.distillation_weight,
            quantization_mode="dynamic" if quant_bits == 32 else req.quantization_mode,
            quantization_bits=quant_bits,
            pos_weight=pos_weight,
            stage_epochs=req.stage_epochs,
            fine_tune_epochs=req.fine_tune_epochs,
            lr=4e-3,
            random_seed=seed,
        )
        export_ok = bool(run_out["operator_report"].get("valid", False))
    except Exception as e:
        export_error = str(e)
        raise HTTPException(status_code=500, detail=f"Compression export failed: {export_error}")

    eff_path = run_out["effective_onnx_path"]
    # Copy to models_dir so existing download routes work cleanly
    dl_filename = f"{req.session_id}_{prefix}.onnx"
    dl_path = safe_join(settings.MODELS_DIR, dl_filename)
    with open(eff_path, "rb") as src, open(dl_path, "wb") as dst:
        dst.write(src.read())

    _, val_p = QuantizationEngine.predict_onnx(eff_path, bundle.X_val)
    val_thr = select_optimal_threshold(bundle.y_val, val_p, cost_fn=cost_fn, cost_fp=cost_fp)
    val_risk = compute_risk_loss(bundle.y_val, val_p, threshold=val_thr, cost_fn=cost_fn, cost_fp=cost_fp)
    _, test_p = QuantizationEngine.predict_onnx(eff_path, bundle.X_test)
    lat_stats = QuantizationEngine.measure_onnx_latency(
        eff_path, bundle.X_test[0], n_warmup=25, n_iterations=200, measure_fresh_rss=True
    )

    sp = run_out["sparsity_info"]
    metrics = evaluate_model_comprehensive(
        y_true=bundle.y_test,
        y_prob=test_p,
        size_bytes=run_out["size_bytes"],
        latency_stats=lat_stats,
        baseline_roc_auc=ws["teacher_roc_auc"],
        threshold=val_thr,
        model_name=f"Compression Studio ({' -> '.join(stage_order) or 'Baseline'})",
        cost_fn=cost_fn,
        cost_fp=cost_fp,
        parameter_count=int(sp.get("total_params", 0)),
        nonzero_count=int(sp.get("nonzero_params", 0)),
        sparsity=float(sp.get("global_sparsity", 0.0)),
    ).to_dict()

    ret_dims = sp.get("hidden_dims", req.student_hidden_dims)
    comp_doc = {
        "executed_stages": run_out["executed_stages"],
        "pruning_type": req.pruning_type,
        "pruning_label": (
            "Physical Structured Unit Removal (rebuilt smaller dense layers)"
            if req.pruning_type == "structured_neurons"
            else "Unstructured L1 Magnitude Zeroing (tensor dimensions unchanged)"
        ),
        "pruning_ratio": req.pruning_ratio,
        "quantization_mode": req.quantization_mode,
        "temperature": req.temperature,
        "distillation_weight": req.distillation_weight,
        "initial_architecture": f"MLP({bundle.X_train.shape[1]} -> {' -> '.join(map(str, req.student_hidden_dims))} -> 1)",
        "retained_architecture": f"MLP({bundle.X_train.shape[1]} -> {' -> '.join(map(str, ret_dims))} -> 1)",
        "retained_hidden_dims": ret_dims,
        "parameter_count": int(sp.get("total_params", 0)),
        "nonzero_count": int(sp.get("nonzero_params", 0)),
        "sparsity": float(sp.get("global_sparsity", 0.0)),
        "serialized_size_bytes": run_out["size_bytes"],
        "serialized_size_kb": round(run_out["size_bytes"] / 1024.0, 2),
        "export_success": export_ok,
        "export_error": export_error,
        "operator_report": run_out["operator_report"],
        "val_l_risk": val_risk,
        "val_threshold": val_thr,
        "metrics": metrics,
        "latency_stats": lat_stats,
        "onnx_path": eff_path,
        "download_model_id": dl_filename,
        "checksum_sha256": compute_file_sha256(eff_path),
    }

    sess["compression"] = comp_doc
    sess["status"] = "COMPRESSION_TESTED"
    _save_session(req.session_id, sess)
    return sess


@router.post("/stage-orders")
def run_six_stage_order_experiments(req: ResearchStageOrdersRequest):
    """Module 3: Execute ALL SIX permutations of {KD, Structured Pruning, INT8 Quantization}."""
    ws = _get_or_rebuild_workspace(req.session_id)
    sess = _get_session_or_404(req.session_id)
    _ensure_teacher_in_workspace(ws, sess)

    bundle: DatasetBundle = ws["bundle"]
    session_dir = ws["session_dir"]
    ds_cfg = sess["dataset"]
    cost_fn = float(ds_cfg["cost_fn"])
    cost_fp = float(ds_cfg["cost_fp"])
    pos_weight = min(max(cost_fn / max(cost_fp, 1e-6), 1.0), 3.0)
    seed = int(ds_cfg["random_seed"])

    results: List[Dict[str, Any]] = []
    for idx, perm in enumerate(ALL_STAGE_PERMUTATIONS, start=1):
        perm_list = list(perm)
        perm_tag = "_".join(s[0] for s in perm_list)
        status = "COMPLETED"
        err_msg = None
        try:
            run_out = execute_student_pipeline(
                X_train=bundle.X_train,
                y_train=bundle.y_train,
                X_val=bundle.X_val,
                y_val=bundle.y_val,
                teacher_train_logits=ws["teacher_train_logits"],
                stage_order=perm_list,
                output_dir=os.path.join(session_dir, "stage_orders"),
                artifact_prefix=f"perm_{idx}_{perm_tag}",
                in_features=bundle.X_train.shape[1],
                student_hidden_dims=(32, 16),
                pruning_type="structured_neurons",
                pruning_ratio=req.pruning_ratio,
                distillation_temperature=req.temperature,
                distillation_alpha=req.distillation_weight,
                quantization_mode=req.quantization_mode,
                quantization_bits=8,
                pos_weight=pos_weight,
                stage_epochs=req.stage_epochs,
                fine_tune_epochs=req.fine_tune_epochs,
                lr=4e-3,
                random_seed=seed,
            )
            eff_path = run_out["effective_onnx_path"]
            _, val_p = QuantizationEngine.predict_onnx(eff_path, bundle.X_val)
            val_thr = select_optimal_threshold(bundle.y_val, val_p, cost_fn=cost_fn, cost_fp=cost_fp)
            val_risk = compute_risk_loss(bundle.y_val, val_p, threshold=val_thr, cost_fn=cost_fn, cost_fp=cost_fp)
            _, test_p = QuantizationEngine.predict_onnx(eff_path, bundle.X_test)
            lat_stats = QuantizationEngine.measure_onnx_latency(eff_path, bundle.X_test[0], n_warmup=20, n_iterations=150)
            sp = run_out["sparsity_info"]
            metrics = evaluate_model_comprehensive(
                y_true=bundle.y_test,
                y_prob=test_p,
                size_bytes=run_out["size_bytes"],
                latency_stats=lat_stats,
                baseline_roc_auc=ws["teacher_roc_auc"],
                threshold=val_thr,
                model_name=f"Order {idx}: {' -> '.join(perm_list)}",
                cost_fn=cost_fn,
                cost_fp=cost_fp,
                parameter_count=int(sp.get("total_params", 0)),
                nonzero_count=int(sp.get("nonzero_params", 0)),
                sparsity=float(sp.get("global_sparsity", 0.0)),
            ).to_dict()
            results.append({
                "order_index": idx,
                "stage_order": perm_list,
                "executed_stages": run_out["executed_stages"],
                "status": status,
                "error": err_msg,
                "config": {
                    "pruning_type": "structured_neurons",
                    "pruning_ratio": req.pruning_ratio,
                    "quantization_mode": req.quantization_mode,
                    "temperature": req.temperature,
                    "distillation_weight": req.distillation_weight,
                },
                "retained_hidden_dims": sp.get("hidden_dims", []),
                "val_l_risk": val_risk,
                "val_roc_auc": round(float(roc_auc_score(bundle.y_val, val_p)) if len(np.unique(bundle.y_val)) > 1 else 0.5, 4),
                "val_pr_auc": round(float(average_precision_score(bundle.y_val, val_p)) if len(np.unique(bundle.y_val)) > 1 else 0.0, 4),
                "metrics": metrics,
                "operator_report": run_out["operator_report"],
                "onnx_path": eff_path,
            })
        except Exception as e:
            results.append({
                "order_index": idx,
                "stage_order": perm_list,
                "status": "FAILED",
                "error": str(e),
            })

    sess["stage_orders"] = {
        "executed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    sess["status"] = "STAGE_ORDERS_COMPLETED"
    _save_session(req.session_id, sess)
    return sess


@router.post("/scheduler")
def run_risk_aware_scheduler(req: ResearchSchedulerRequest):
    """
    Module 4: Risk-aware validation-driven scheduler.
    Evaluates candidates strictly on validation data, rejects infeasible candidates,
    ranks feasible candidates by J(c), selects best P (or reports explicit infeasibility),
    and evaluates the selected candidate ONCE on held-out test data.
    """
    ws = _get_or_rebuild_workspace(req.session_id)
    sess = _get_session_or_404(req.session_id)
    _ensure_teacher_in_workspace(ws, sess)

    bundle: DatasetBundle = ws["bundle"]
    session_dir = ws["session_dir"]
    ds_cfg = sess["dataset"]
    seed = int(ds_cfg["random_seed"])

    constraints = SchedulerConstraints(
        epsilon=req.epsilon_risk,
        b_max_kb=req.b_max_kb,
        m_max_mb=req.m_max_mb,
        t_max_ms=req.t_max_ms,
        cost_fn=req.cost_fn,
        cost_fp=req.cost_fp,
    )
    grid = ValidationDrivenScheduler.build_candidate_grid(compact=req.compact_grid, include_static_quant=True)
    sched_dir = os.path.join(session_dir, "scheduler_candidates")

    # Recompute teacher val L_risk under user's specified C_FN / C_FP
    t_val_probs = ws["teacher"].predict_proba(bundle.X_val)
    t_val_thr = select_optimal_threshold(bundle.y_val, t_val_probs, cost_fn=req.cost_fn, cost_fp=req.cost_fp)
    t_val_risk = compute_risk_loss(bundle.y_val, t_val_probs, threshold=t_val_thr, cost_fn=req.cost_fn, cost_fp=req.cost_fp)

    sched_res = ValidationDrivenScheduler.select_configuration(
        X_train=bundle.X_train,
        y_train=bundle.y_train,
        X_val=bundle.X_val,
        y_val=bundle.y_val,
        teacher_train_logits=ws["teacher_train_logits"],
        teacher_val_l_risk=t_val_risk,
        constraints=constraints,
        output_dir=sched_dir,
        candidate_grid=grid,
        student_hidden_dims=(32, 16),
        stage_epochs=req.stage_epochs,
        fine_tune_epochs=req.fine_tune_epochs,
        n_latency_warmup=15,
        n_latency_iters=100,
        random_seed=seed,
    )

    test_evaluation = None
    selected_download_id = None
    if sched_res.feasible and sched_res.selected is not None:
        sel = sched_res.selected
        # Copy selected ONNX to models_dir for export/download
        selected_download_id = f"{req.session_id}_selected_P.onnx"
        dl_path = safe_join(settings.MODELS_DIR, selected_download_id)
        with open(sel.onnx_path, "rb") as src, open(dl_path, "wb") as dst:
            dst.write(src.read())

        # Single held-out test evaluation AFTER validation selection
        _, test_p = QuantizationEngine.predict_onnx(sel.onnx_path, bundle.X_test)
        lat_stats = QuantizationEngine.measure_onnx_latency(
            sel.onnx_path, bundle.X_test[0], n_warmup=30, n_iterations=250, measure_fresh_rss=True
        )
        test_evaluation = evaluate_model_comprehensive(
            y_true=bundle.y_test,
            y_prob=test_p,
            size_bytes=sel.size_bytes,
            latency_stats=lat_stats,
            baseline_roc_auc=ws["teacher_roc_auc"],
            threshold=sel.val_threshold,
            model_name=f"P: TinyAI Selected ({' -> '.join(sel.config.stage_order)})",
            cost_fn=req.cost_fn,
            cost_fp=req.cost_fp,
            parameter_count=sel.parameter_count,
            nonzero_count=sel.nonzero_count,
        ).to_dict()

        # Persist experiment in ExperimentRegistry
        exp_rec = ExperimentRecord(
            experiment_id=f"exp_{req.session_id}",
            name=f"{bundle.name} Validation-Driven Scheduler (P)",
            created_at=time.time(),
            status="COMPLETED",
            dataset_id=ds_cfg["dataset_id"],
            dataset_name=bundle.name,
            dataset_fingerprint=(bundle.metadata or {}).get("split_fingerprint", req.session_id),
            random_seed=seed,
            baseline_config={"teacher": (sess.get("training") or {}).get("teacher", {}).get("model_type", "lightgbm")},
            baseline_metrics=(sess.get("training") or {}).get("teacher", {}).get("metrics", {}),
            compression_config=sel.config.to_dict(),
            optimized_metrics=test_evaluation,
            comparison={
                "objective_j": sel.objective_j,
                "n_feasible": sched_res.n_feasible,
                "n_total": sched_res.n_total,
                "val_l_risk": sel.val_l_risk,
                "size_kb": sel.size_kb,
            },
            artifacts=[{
                "name": selected_download_id,
                "path": dl_path,
                "size_kb": sel.size_kb,
                "sha256": compute_file_sha256(dl_path),
                "type": "model_onnx",
            }],
            logs=[
                f"Evaluated {sched_res.n_total} candidates strictly on validation set ({sched_res.n_feasible} feasible).",
                f"Selected {sel.config.candidate_id}: J(c)={sel.objective_j}, Size={sel.size_kb} KB, p95={sel.t95_ms} ms.",
                f"Evaluated once on held-out test set: PR-AUC={test_evaluation['pr_auc']}, ROC-AUC={test_evaluation['roc_auc']}.",
            ],
            completed_at=time.time(),
        )
        registry.save_experiment(exp_rec)

    ranked_candidates = sorted(
        sched_res.all_candidates,
        key=lambda c: (not c.feasible, c.objective_j, c.t95_ms, c.size_bytes),
    )

    sess["scheduler"] = {
        "executed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_split": "validation_only",
        "teacher_val_l_risk": t_val_risk,
        "feasible": sched_res.feasible,
        "n_feasible": sched_res.n_feasible,
        "n_total": sched_res.n_total,
        "infeasibility_reasons": sched_res.infeasibility_reasons,
        "constraints": constraints.to_dict(),
        "selected": sched_res.selected.to_dict() if sched_res.selected else None,
        "selected_download_id": selected_download_id,
        "random_feasible": sched_res.random_feasible.to_dict() if sched_res.random_feasible else None,
        "test_evaluation": test_evaluation,
        "candidates": [c.to_dict() for c in ranked_candidates],
    }
    sess["status"] = "SCHEDULER_SELECTED" if sched_res.feasible else "SCHEDULER_INFEASIBLE"
    _save_session(req.session_id, sess)
    return sess


@router.post("/baselines")
def run_paper_baselines_comparison(req: ResearchBaselinesRequest):
    """Module 5: Execute all paper baselines B0-B9 and P on the active dataset & seed."""
    ws = _get_or_rebuild_workspace(req.session_id)
    sess = _get_session_or_404(req.session_id)
    ds_cfg = sess["dataset"]

    if ds_cfg["source_type"] == "uploaded":
        raise HTTPException(
            status_code=400,
            detail="Full B0-B9 automated harness currently executes on named benchmark datasets; for uploaded CSVs use Modules 1-4 directly.",
        )

    out = run_single_dataset_seed(
        dataset_id=ds_cfg["dataset_id"],
        seed=int(ds_cfg["random_seed"]),
        output_dir=ws["session_dir"],
        n_samples=int(ds_cfg["n_samples"]),
        b_max_kb=req.b_max_kb,
        m_max_mb=req.m_max_mb,
        t_max_ms=req.t_max_ms,
        epsilon_risk=req.epsilon_risk,
        stage_epochs=req.stage_epochs,
        fine_tune_epochs=req.fine_tune_epochs,
        n_warmup=20,
        n_iterations=100,
        compact_grid=True,
    )

    rows = []
    for rec in out["records"]:
        if rec["method"].startswith("B6_"):
            continue
        m = rec.get("metrics") or {}
        rows.append({
            "method": rec["method"],
            "model_name": m.get("model_name", rec["method"]),
            "feasible": rec["feasible"],
            "runtime": rec.get("runtime", "onnxruntime"),
            "roc_auc": m.get("roc_auc"),
            "pr_auc": m.get("pr_auc"),
            "f1": m.get("f1"),
            "brier_score": m.get("brier_score"),
            "ece": m.get("expected_calibration_error"),
            "l_risk": m.get("l_risk"),
            "model_size_kb": m.get("model_size_kb"),
            "p95_latency_ms": m.get("latency_p95_ms"),
            "peak_memory_mb": m.get("peak_memory_mb"),
            "constraint_violations": rec.get("constraint_violations", []),
        })

    sess["baselines"] = {
        "executed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_id": ds_cfg["dataset_id"],
        "seed": ds_cfg["random_seed"],
        "rows": rows,
    }
    sess["status"] = "BASELINES_COMPARED"
    _save_session(req.session_id, sess)
    return sess


@router.get("/multiseed-results")
def get_persisted_multiseed_results():
    """Returns persisted 5-seed paper_experiments.json results if generated."""
    path = safe_join(settings.RESULTS_DIR, "paper_experiments.json")
    if not os.path.exists(path):
        return {"available": False, "message": "Multi-seed experiment results have not been generated yet."}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"available": True, "data": data}


@router.post("/benchmark")
def export_and_benchmark_model(req: ResearchBenchmarkRequest):
    """
    Module 6: Export selected/compressed ONNX model, create deployment ZIP, verify ONNX loads,
    run real inference, measure serialized size, median & p95 latency, fresh-process peak RSS,
    and record host CPU/runtime details. Reports Raspberry Pi as pending unless physical measurements uploaded.
    """
    ws = _get_or_rebuild_workspace(req.session_id)
    sess = _get_session_or_404(req.session_id)
    bundle: DatasetBundle = ws["bundle"]

    onnx_path = None
    model_label = None
    if req.artifact_key == "selected" and sess.get("scheduler", {}).get("selected"):
        onnx_path = sess["scheduler"]["selected"]["onnx_path"]
        model_label = "Selected Scheduler Model (P)"
    elif req.artifact_key == "compressed" and sess.get("compression"):
        onnx_path = sess["compression"]["onnx_path"]
        model_label = "Compression Studio Model"
    elif sess.get("training", {}).get("student_distilled"):
        onnx_path = sess["training"]["student_distilled"]["onnx_path"]
        model_label = "Distilled Student (FP32)"

    if not onnx_path or not os.path.exists(onnx_path):
        raise HTTPException(
            status_code=400,
            detail="No exported student model found in this session. Run Compression Studio or Adaptive Scheduler first.",
        )

    # 1. Verify ONNX model loads & inspect operators
    op_report = QuantizationEngine.inspect_onnx_operators(onnx_path)
    if not op_report.get("valid"):
        raise HTTPException(status_code=500, detail=f"ONNX verification failed: {op_report.get('error')}")

    # 2. Run actual inference via ONNX Runtime on sample
    sample_x = (
        np.array(req.sample_features, dtype=np.float32).reshape(1, -1)
        if req.sample_features
        else bundle.X_test[0:1].astype(np.float32)
    )
    if sample_x.shape[1] != bundle.X_test.shape[1]:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {bundle.X_test.shape[1]} features, got {sample_x.shape[1]}.",
        )
    logits, probs = QuantizationEngine.predict_onnx(onnx_path, sample_x)

    # 3. Measure serialized size, median/p95 latency, and fresh-subprocess peak RSS on Desktop CPU
    size_bytes = os.path.getsize(onnx_path)
    lat_stats = QuantizationEngine.measure_onnx_latency(
        onnx_path,
        sample_x,
        n_warmup=req.n_warmup,
        n_iterations=req.n_iterations,
        measure_fresh_rss=True,
    )

    # 4. Copy ONNX to models_dir and create complete self-contained deployment ZIP
    export_model_id = f"{req.session_id}_deploy.onnx"
    export_model_path = safe_join(settings.MODELS_DIR, export_model_id)
    with open(onnx_path, "rb") as src, open(export_model_path, "wb") as dst:
        dst.write(src.read())

    pkg_name = f"tinyai_package_{req.session_id}"
    schema = _bundle_to_preprocessor_schema(bundle)
    zip_path = ModelPackager.create_deployment_package(
        model_onnx_path=export_model_path,
        schema=schema,
        metadata={
            "session_id": req.session_id,
            "model_label": model_label,
            "dataset_name": bundle.name,
            "serialized_size_bytes": size_bytes,
            "latency_p50_ms": lat_stats["p50_ms"],
            "latency_p95_ms": lat_stats["p95_ms"],
            "peak_rss_mb": lat_stats["peak_rss_mb"],
            "memory_tool": lat_stats["memory_tool"],
            "runtime": lat_stats["runtime"],
        },
        package_name=pkg_name,
    )

    import onnxruntime as ort
    bench_doc = {
        "executed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_label": model_label,
        "onnx_load_verified": True,
        "checksum_sha256": compute_file_sha256(onnx_path),
        "serialized_size_bytes": size_bytes,
        "serialized_size_kb": round(size_bytes / 1024.0, 2),
        "sample_inference": {
            "logit": round(float(logits[0]), 6),
            "probability": round(float(probs[0]), 6),
            "predicted_class": int(probs[0] >= 0.5),
            "ground_truth_first_test_row": int(bundle.y_test[0]) if not req.sample_features else None,
        },
        "desktop_cpu_benchmark": {
            "median_ms": lat_stats["p50_ms"],
            "p95_ms": lat_stats["p95_ms"],
            "p99_ms": lat_stats["p99_ms"],
            "mean_ms": lat_stats["mean_ms"],
            "cold_start_ms": lat_stats["cold_start_ms"],
            "throughput_qps": lat_stats["throughput_qps"],
            "peak_rss_mb": lat_stats["peak_rss_mb"],
            "memory_tool": lat_stats["memory_tool"],
            "protocol": f"batch_size=1, intra_op_num_threads=1, warmup={req.n_warmup}, iters={req.n_iterations}",
        },
        "hardware_and_runtime": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "onnxruntime_version": ort.__version__,
            "provider": "CPUExecutionProvider",
        },
        "operator_report": op_report,
        "downloads": {
            "onnx_url": f"/api/v1/models/{export_model_id}/download",
            "package_zip_url": f"/api/v1/packages/{pkg_name}/download",
            "cpp_header_url": f"/api/v1/models/{export_model_id}/export/cpp",
        },
        "raspberry_pi": sess.get("rpi_benchmark") or {
            "status": "PENDING_PHYSICAL_HARDWARE",
            "message": (
                "No physical Raspberry Pi measurement has been uploaded for this artifact. "
                "Simulation values are never substituted for physical ARM hardware measurements."
            ),
        },
    }

    sess["benchmark"] = bench_doc
    sess["status"] = "BENCHMARKED"
    _save_session(req.session_id, sess)
    return sess


@router.get("/benchmark/rpi-script")
def download_rpi_benchmark_script(n_features: int = 30):
    """Downloads a standalone Raspberry Pi ONNX Runtime benchmark script to run on real ARM hardware."""
    script = f'''"""
TinyAI Physical Raspberry Pi Benchmark Runner.
Run on actual Raspberry Pi hardware alongside the exported `model.onnx` from the deployment ZIP.
Outputs JSON matching `/api/v1/research/benchmark/rpi-upload`.
"""
import json, os, platform, sys, time
import numpy as np
import onnxruntime as ort
import psutil

def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "model.onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    dim = sess.get_inputs()[0].shape[1] or {n_features}
    x = np.zeros((1, int(dim)), dtype=np.float32)

    for _ in range(50):
        sess.run(None, {{inp: x}})

    lat = []
    for _ in range(500):
        t0 = time.perf_counter()
        sess.run(None, {{inp: x}})
        lat.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(lat)
    rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    print(json.dumps({{
        "device_model": platform.machine(),
        "os_image": platform.platform(),
        "onnxruntime_version": ort.__version__,
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "peak_rss_mb": round(rss, 2),
        "model_size_bytes": os.path.getsize(model_path),
        "n_iterations": 500
    }}, indent=2))

if __name__ == "__main__":
    main()
'''
    return Response(
        content=script,
        media_type="text/x-python",
        headers={"Content-Disposition": 'attachment; filename="tinyai_rpi_benchmark.py"'},
    )


@router.post("/benchmark/rpi-upload")
def upload_physical_rpi_measurement(req: RpiBenchmarkUploadRequest):
    """Records genuine physical Raspberry Pi measurements without any simulated substitution."""
    sess = _get_session_or_404(req.session_id)
    if req.artifact_sha256 and sess.get("benchmark", {}).get("checksum_sha256"):
        if req.artifact_sha256 != sess["benchmark"]["checksum_sha256"]:
            raise HTTPException(
                status_code=400,
                detail="Artifact SHA-256 mismatch: Raspberry Pi measurement does not match the exported model artifact.",
            )
    rpi_doc = {
        "status": "MEASURED_ON_HARDWARE",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device_model": req.device_model,
        "os_image": req.os_image,
        "cpu_governor": req.cpu_governor,
        "onnxruntime_version": req.onnxruntime_version,
        "median_ms": req.median_ms,
        "p95_ms": req.p95_ms,
        "peak_rss_mb": req.peak_rss_mb,
        "model_size_bytes": req.model_size_bytes,
        "n_iterations": req.n_iterations,
        "artifact_sha256": req.artifact_sha256,
    }
    sess["rpi_benchmark"] = rpi_doc
    if sess.get("benchmark"):
        sess["benchmark"]["raspberry_pi"] = rpi_doc
    _save_session(req.session_id, sess)
    return sess


@router.get("/history")
def list_research_history():
    """Module 8: Returns persisted research sessions ordered newest-first."""
    sessions = _load_sessions()
    ordered = sorted(sessions.values(), key=lambda s: s.get("created_at", 0.0), reverse=True)
    return {
        "count": len(ordered),
        "sessions": ordered,
    }


@router.get("/session/{session_id}")
def get_research_session(session_id: str):
    """Retrieves a persisted research session by ID."""
    return _get_session_or_404(session_id)


@router.get("/evidence/manifest")
def get_evidence_manifest():
    """Module 9: Lists all generated Research Evidence Centre files, PNG figures, and ZIP bundle."""
    evidence_dir = safe_join(settings.RESULTS_DIR, "evidence")
    if not os.path.isdir(evidence_dir):
        return {"available": False, "files": [], "figures": [], "bundle_available": False}

    files = []
    for fname in sorted(os.listdir(evidence_dir)):
        fpath = os.path.join(evidence_dir, fname)
        if os.path.isfile(fpath) and fname != "research_evidence_bundle.zip":
            files.append({
                "name": fname,
                "size_bytes": os.path.getsize(fpath),
                "sha256": compute_file_sha256(fpath),
                "download_url": f"/api/v1/research/evidence/file/{fname}",
            })

    figures_dir = os.path.join(evidence_dir, "paper_figures")
    figures = []
    if os.path.isdir(figures_dir):
        for fname in sorted(os.listdir(figures_dir)):
            fpath = os.path.join(figures_dir, fname)
            if os.path.isfile(fpath) and fname.endswith(".png"):
                figures.append({
                    "name": fname,
                    "size_bytes": os.path.getsize(fpath),
                    "url": f"/api/v1/research/evidence/figure/{fname}",
                })

    bundle_path = os.path.join(evidence_dir, "research_evidence_bundle.zip")
    manifest_json = None
    manifest_path = os.path.join(evidence_dir, "experiment_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest_json = json.load(mf)

    return {
        "available": len(files) > 0,
        "manifest": manifest_json,
        "files": files,
        "figures": figures,
        "bundle_available": os.path.exists(bundle_path),
        "bundle_url": "/api/v1/research/evidence/bundle",
        "bundle_size_bytes": os.path.getsize(bundle_path) if os.path.exists(bundle_path) else 0,
    }


@router.get("/evidence/file/{filename}")
def download_evidence_file(filename: str):
    """Downloads a generated Research Evidence Centre artifact safely."""
    safe_name = os.path.basename(filename)
    evidence_dir = safe_join(settings.RESULTS_DIR, "evidence")
    fpath = safe_join(evidence_dir, safe_name)
    if not os.path.isfile(fpath):
        raise HTTPException(status_code=404, detail="Evidence file not found.")
    return FileResponse(fpath, filename=safe_name)


@router.get("/evidence/figure/{filename}")
def get_evidence_figure(filename: str):
    """Serves a generated research PNG figure safely."""
    safe_name = os.path.basename(filename)
    figures_dir = safe_join(settings.RESULTS_DIR, "evidence", "paper_figures")
    fpath = safe_join(figures_dir, safe_name)
    if not os.path.isfile(fpath):
        raise HTTPException(status_code=404, detail="Figure not found.")
    return FileResponse(fpath, media_type="image/png", filename=safe_name)


@router.get("/evidence/bundle")
def download_evidence_bundle():
    """Downloads the complete research_evidence_bundle.zip archive."""
    bundle_path = safe_join(settings.RESULTS_DIR, "evidence", "research_evidence_bundle.zip")
    if not os.path.isfile(bundle_path):
        raise HTTPException(status_code=404, detail="Research evidence bundle not found.")
    return FileResponse(bundle_path, media_type="application/zip", filename="research_evidence_bundle.zip")


# ---------------------------------------------------------------------------
# Paper Summary Endpoint — verified hardcoded results from the published paper
# ---------------------------------------------------------------------------

@paper_router.get("/paper/summary")
def get_paper_summary():
    """
    Returns the verified empirical results from the TinyAI RG-PACS paper as a
    structured JSON object. All numbers are hardcoded from the final paper tables
    and must not be altered without a corresponding paper revision.
    """
    return {
        "paper_title": "TinyAI: Quantization, Pruning, and Distillation Pipeline for Enterprise Analytics Edge Devices",
        "method": "RG-PACS (Risk-Gated, Permutation-Adaptive Compression Scheduling)",
        "n_datasets": 4,
        "n_seeds": 6,
        "n_baselines": 11,
        "avg_raw_size_reduction_x": 48.5,
        "avg_zip_size_reduction_x": 52.5,
        "avg_p95_latency_reduction_x": 22.8,
        "avg_peak_ram_reduction_x": 2.6,
        "h1_satisfied_datasets": 4,
        "h2_satisfied_datasets": 4,
        "holm_significant_comparisons": 0,
        "holm_total_comparisons": 12,
        "holm_exact_floor": 0.1250,
        "rq4_spearman_rho": 0.028,
        "rq4_spearman_p": 0.6022,
        "rq4_n_onnx_evaluations": 360,
        "proof_zip_size_kb": 516.0,
        "reproducibility_package_kb": 260.7,
        "deployment_target": "Single-threaded x86-64 CPU (Intel i7-13620H)",
        "runtime": "ONNX Runtime 1.31.0 CPUExecutionProvider",
        "datasets": [
            {
                "name": "Credit Card Fraud (ULB)",
                "source": "OpenML 1597",
                "rows": 100000,
                "features": 30,
                "positives_pct": 0.18,
                "cfn_cfp": "50:1",
                "split": "chronological 70/15/15",
                "sha256_prefix": "990eca3c09",
            },
            {
                "name": "Census Income (Adult)",
                "source": "OpenML 1590",
                "rows": 20000,
                "features": 14,
                "positives_pct": 23.94,
                "cfn_cfp": "1:1",
                "split": "stratified 70/15/15",
                "sha256_prefix": "f2dd569d37",
            },
            {
                "name": "Default Credit (Taiwan)",
                "source": "OpenML 42477",
                "rows": 20000,
                "features": 23,
                "positives_pct": 22.12,
                "cfn_cfp": "5:1",
                "split": "stratified 70/15/15",
                "sha256_prefix": "49032480ef",
            },
            {
                "name": "Bank Marketing (UCI)",
                "source": "OpenML 1461",
                "rows": 20000,
                "features": 15,
                "positives_pct": 11.70,
                "cfn_cfp": "2:1",
                "split": "stratified 70/15/15",
                "sha256_prefix": "af501c9fc5",
            },
        ],
        "per_dataset_results": {
            "fraud": {
                "method_P": {
                    "roc_auc": 0.9829,
                    "pr_auc": 0.8934,
                    "f1": 0.763,
                    "raw_kb": 6.13,
                    "zip_kb": 2.42,
                    "p95_ms": 0.0221,
                    "rss_mb": 55.3,
                },
                "teacher_B0": {
                    "roc_auc": 0.9762,
                    "pr_auc": 0.8079,
                    "raw_kb": 13.74,
                    "p95_ms": 0.5226,
                    "rss_mb": 141.6,
                },
            },
            "adult": {
                "method_P": {
                    "roc_auc": 0.9004,
                    "pr_auc": 0.7596,
                    "f1": 0.649,
                    "raw_kb": 5.76,
                    "zip_kb": 2.04,
                    "p95_ms": 0.0226,
                    "rss_mb": 55.4,
                },
                "teacher_B0": {
                    "roc_auc": 0.9257,
                    "pr_auc": 0.8256,
                    "raw_kb": 496.89,
                    "p95_ms": 0.5056,
                    "rss_mb": 143.3,
                },
            },
            "default_credit": {
                "method_P": {
                    "roc_auc": 0.7723,
                    "pr_auc": 0.5389,
                    "f1": 0.494,
                    "raw_kb": 5.97,
                    "zip_kb": 2.27,
                    "p95_ms": 0.0175,
                    "rss_mb": 55.3,
                },
                "teacher_B0": {
                    "roc_auc": 0.7825,
                    "pr_auc": 0.5653,
                    "raw_kb": 258.90,
                    "p95_ms": 0.3989,
                    "rss_mb": 142.3,
                },
            },
            "bank_marketing": {
                "method_P": {
                    "roc_auc": 0.7555,
                    "pr_auc": 0.3613,
                    "f1": 0.371,
                    "raw_kb": 5.78,
                    "zip_kb": 2.08,
                    "p95_ms": 0.0174,
                    "rss_mb": 55.4,
                },
                "teacher_B0": {
                    "roc_auc": 0.7955,
                    "pr_auc": 0.4259,
                    "raw_kb": 358.43,
                    "p95_ms": 0.3865,
                    "rss_mb": 142.6,
                },
            },
        },
        "wilcoxon_tests": [
            {"comparison": "P vs B5", "dataset": "Fraud",   "w_t_l": "4/0/2", "delta_mean":  0.0122, "cohen_d":  0.41, "p_raw": 0.5625, "p_holm": 1.0,    "significant": False},
            {"comparison": "P vs B5", "dataset": "Adult",   "w_t_l": "2/0/4", "delta_mean": -0.0006, "cohen_d": -0.22, "p_raw": 0.5625, "p_holm": 1.0,    "significant": False},
            {"comparison": "P vs B5", "dataset": "Default", "w_t_l": "5/0/1", "delta_mean":  0.0050, "cohen_d":  1.15, "p_raw": 0.0625, "p_holm": 0.25,   "significant": False},
            {"comparison": "P vs B5", "dataset": "Bank",    "w_t_l": "5/0/1", "delta_mean":  0.0087, "cohen_d":  0.71, "p_raw": 0.1562, "p_holm": 0.4688, "significant": False},
            {"comparison": "P vs B7", "dataset": "Fraud",   "w_t_l": "6/0/0", "delta_mean":  0.0836, "cohen_d": 29.60, "p_raw": 0.0312, "p_holm": 0.125,  "significant": False},
            {"comparison": "P vs B7", "dataset": "Adult",   "w_t_l": "6/0/0", "delta_mean":  0.0362, "cohen_d":  6.11, "p_raw": 0.0312, "p_holm": 0.125,  "significant": False},
            {"comparison": "P vs B7", "dataset": "Default", "w_t_l": "5/0/1", "delta_mean":  0.0116, "cohen_d":  0.81, "p_raw": 0.1562, "p_holm": 0.3125, "significant": False},
            {"comparison": "P vs B7", "dataset": "Bank",    "w_t_l": "4/0/2", "delta_mean":  0.0177, "cohen_d":  0.50, "p_raw": 0.3125, "p_holm": 0.3125, "significant": False},
            {"comparison": "P vs B9", "dataset": "Fraud",   "w_t_l": "5/0/1", "delta_mean":  0.0595, "cohen_d":  0.94, "p_raw": 0.0938, "p_holm": 0.1875, "significant": False},
            {"comparison": "P vs B9", "dataset": "Adult",   "w_t_l": "6/0/0", "delta_mean":  0.0036, "cohen_d":  1.04, "p_raw": 0.0312, "p_holm": 0.125,  "significant": False},
            {"comparison": "P vs B9", "dataset": "Default", "w_t_l": "5/0/1", "delta_mean":  0.0028, "cohen_d":  0.95, "p_raw": 0.0625, "p_holm": 0.1875, "significant": False},
            {"comparison": "P vs B9", "dataset": "Bank",    "w_t_l": "2/0/4", "delta_mean":  0.0027, "cohen_d":  0.15, "p_raw": 1.0,    "p_holm": 1.0,    "significant": False},
        ],
    }
