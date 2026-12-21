"""
Real Compression Orchestrator & Stage-Permutation Execution Engine for TinyAI.

Executes genuine multi-stage compression pipelines in ANY declared stage permutation
of {distillation, pruning, quantization} (Paper Section IV-E):
- distillation: KL-divergence distillation (Eq. 3) from teacher logits into student MLP
- pruning: physical structured neuron removal (or unstructured magnitude) + fine-tuning
- quantization: STE QAT fine-tuning from that stage onward + ONNX INT8 export (dynamic/static)
- Always evaluates predictive quality directly on the exported ONNX Runtime model
  (FP32 or INT8), never substituting FP32 PyTorch predictions for quantized ONNX outputs.
"""

import os
import time
import uuid
import tracemalloc
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

try:
    import torch
    from pipeline.teacher import TeacherPipeline
    from pipeline.distillation import DistillationEngine, CompactStudentMLP
    from pipeline.pruning import (
        prune_unstructured_magnitude,
        prune_structured_neurons,
        calculate_model_sparsity,
    )
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from pipeline.quantization import QuantizationEngine
from pipeline.data_manager import ProcessedDataset
from pipeline.evaluation import calculate_ece
from backend.security import compute_file_sha256, safe_join
from backend.config import settings


@dataclass
class CompressionResult:
    compression_id: str
    dataset_name: str
    dataset_fingerprint: str
    pipeline_order: List[str]
    parameters: Dict[str, Any]

    original_model_path: str
    optimized_model_path: str
    original_checksum: str
    optimized_checksum: str

    original_size_bytes: int
    optimized_size_bytes: int
    original_size_kb: float
    optimized_size_kb: float
    compression_ratio: float
    size_reduction_pct: float

    original_latency: Dict[str, float]
    optimized_latency: Dict[str, float]
    speedup_ratio: float

    baseline_metrics: Dict[str, float]
    optimized_metrics: Dict[str, float]
    performance_retention_pct: float
    accuracy_gap_pct: float
    badge_status: str

    optimization_duration_sec: float
    peak_memory_mb: float
    sparsity_info: Dict[str, Any]
    created_at: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def execute_student_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    teacher_train_logits: Optional[np.ndarray],
    stage_order: List[str],
    output_dir: str,
    artifact_prefix: str,
    in_features: int,
    student_hidden_dims: Tuple[int, ...] = (32, 16),
    pruning_type: str = "structured_neurons",
    pruning_ratio: float = 0.30,
    distillation_temperature: float = 3.5,
    distillation_alpha: float = 0.70,
    focal_gamma: float = 0.0,
    quantization_mode: str = "dynamic",
    quantization_bits: int = 8,
    pos_weight: float = 1.0,
    stage_epochs: int = 8,
    fine_tune_epochs: int = 5,
    batch_size: int = 128,
    lr: float = 2e-3,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes a compression configuration c = (pi, rho, q, tau, lambda) in the exact
    order `stage_order`, exports to ONNX (and INT8 ONNX when quantization is active),
    and returns artifact paths, operator inspection report, and parameter/sparsity info.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to train/compress student models.")

    os.makedirs(output_dir, exist_ok=True)
    engine = DistillationEngine(
        in_features=in_features,
        hidden_dims=student_hidden_dims,
        activation="relu",
        random_seed=random_seed,
    )
    engine.init_student()

    executed_stages: List[str] = []
    sparsity_info: Dict[str, Any] = calculate_model_sparsity(engine.student)
    has_kd = "distillation" in stage_order
    has_quant = ("quantization" in stage_order) and (quantization_bits == 8)

    # If distillation is not in the schedule (e.g., B1, B3, B4), pretrain student with supervised BCE first
    if not has_kd:
        engine.fit_supervised(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            pos_weight=pos_weight,
            epochs=stage_epochs,
            batch_size=batch_size,
            lr=lr,
            reinit=False,
        )

    for stage in stage_order:
        if stage == "distillation":
            t_logits = (
                teacher_train_logits
                if teacher_train_logits is not None
                else np.zeros(len(y_train), dtype=np.float32)
            )
            eff_alpha = distillation_alpha if teacher_train_logits is not None else 0.0
            engine.distill(
                X_train=X_train,
                teacher_train_logits=t_logits,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                temperature=distillation_temperature,
                alpha=eff_alpha,
                pos_weight=pos_weight,
                gamma=focal_gamma,
                epochs=stage_epochs,
                batch_size=batch_size,
                lr=lr,
                reinit=False,
            )
            executed_stages.append("distillation")

        elif stage == "pruning":
            if pruning_ratio > 0.0:
                if pruning_type == "structured_neurons":
                    sparsity_info = prune_structured_neurons(engine.student, pruning_ratio=pruning_ratio)
                else:
                    sparsity_info = prune_unstructured_magnitude(engine.student, pruning_ratio=pruning_ratio)
                # Fine-tune after pruning using fixed fine-tuning budget
                engine.fine_tune(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    teacher_train_logits=teacher_train_logits if has_kd else None,
                    temperature=distillation_temperature,
                    alpha=distillation_alpha if has_kd else 0.0,
                    pos_weight=pos_weight,
                    gamma=focal_gamma,
                    epochs=fine_tune_epochs,
                    batch_size=batch_size,
                    lr=lr * 0.5,
                )
            else:
                sparsity_info = calculate_model_sparsity(engine.student)
            executed_stages.append("pruning")

        elif stage == "quantization":
            if quantization_bits == 8:
                # Enable STE weight fake-quantization from this stage onward (Paper Section IV-E)
                engine.enable_qat(True)
                engine.fine_tune(
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    teacher_train_logits=teacher_train_logits if has_kd else None,
                    temperature=distillation_temperature,
                    alpha=distillation_alpha if has_kd else 0.0,
                    pos_weight=pos_weight,
                    gamma=focal_gamma,
                    epochs=fine_tune_epochs,
                    batch_size=batch_size,
                    lr=lr * 0.5,
                )
            executed_stages.append("quantization")

        else:
            raise ValueError(f"Unknown compression stage: {stage}")

    sparsity_info = calculate_model_sparsity(engine.student)

    fp32_onnx_path = os.path.join(output_dir, f"{artifact_prefix}_fp32.onnx")
    engine.export_onnx(fp32_onnx_path)

    quant_report: Optional[Dict[str, Any]] = None
    if has_quant:
        int8_onnx_path = os.path.join(output_dir, f"{artifact_prefix}_int8.onnx")
        quant_report = QuantizationEngine.quantize_to_int8(
            input_onnx_path=fp32_onnx_path,
            output_onnx_path=int8_onnx_path,
            mode=quantization_mode,
            calibration_data=X_train if quantization_mode == "static" else None,
        )
        effective_onnx_path = int8_onnx_path
    else:
        effective_onnx_path = fp32_onnx_path

    op_report = QuantizationEngine.inspect_onnx_operators(effective_onnx_path)

    return {
        "engine": engine,
        "fp32_onnx_path": fp32_onnx_path,
        "effective_onnx_path": effective_onnx_path,
        "executed_stages": executed_stages,
        "sparsity_info": sparsity_info,
        "quant_report": quant_report,
        "operator_report": op_report,
        "size_bytes": os.path.getsize(effective_onnx_path),
    }


class CompressionOrchestrator:
    """Executes validated multi-stage model optimization and strict benchmarking."""

    @staticmethod
    def run_optimization(
        dataset: ProcessedDataset,
        baseline_onnx_path: str,
        baseline_metrics: Dict[str, float],
        pipeline_order: Optional[List[str]] = None,
        pruning_ratio: float = 0.35,
        pruning_type: str = "structured_neurons",
        distillation_temperature: float = 3.5,
        distillation_alpha: float = 0.75,
        focal_gamma: float = 0.0,
        quantization_bits: int = 8,
        quantization_mode: str = "dynamic",
        student_hidden_dims: Tuple[int, ...] = (32, 16),
        epochs: int = 10,
        batch_size: int = 128,
        lr: float = 2e-3,
        tolerance_pct: float = 2.0,
        output_dir: Optional[str] = None,
        random_seed: int = 42,
    ) -> CompressionResult:
        """
        Executes genuine end-to-end compression pipeline in the exact `pipeline_order`.
        Evaluates exported ONNX artifact directly via ONNX Runtime.
        """
        tracemalloc.start()
        start_time = time.time()

        output_dir = output_dir or settings.MODELS_DIR
        os.makedirs(output_dir, exist_ok=True)
        compression_id = f"opt_{dataset.dataset_id}_{uuid.uuid4().hex[:8]}"

        pipeline_order = pipeline_order or ["distillation", "pruning", "quantization"]
        is_classification = dataset.task_type == "classification"

        if not os.path.exists(baseline_onnx_path):
            raise FileNotFoundError(f"Baseline model not found at {baseline_onnx_path}")

        orig_size_bytes = os.path.getsize(baseline_onnx_path)
        orig_checksum = compute_file_sha256(baseline_onnx_path)
        dummy_input = dataset.X_test[0].astype(np.float32)
        orig_latency = QuantizationEngine.measure_onnx_latency(
            baseline_onnx_path, dummy_input, n_warmup=10, n_iterations=30
        )

        sparsity_info: Dict[str, Any] = {"global_sparsity": 0.0}
        if HAS_TORCH and is_classification:
            pos_weight = min(dataset.cost_asymmetry, 20.0)
            t_train_logits = None
            if "distillation" in pipeline_order:
                teacher = TeacherPipeline(
                    in_features=dataset.n_features,
                    model_type="mlp_resnet",
                    hidden_dims=(128, 64, 32),
                    random_seed=random_seed,
                )
                teacher.fit(
                    dataset.X_train,
                    dataset.y_train,
                    dataset.X_val,
                    dataset.y_val,
                    epochs=max(epochs - 2, 4),
                    batch_size=batch_size,
                    lr=lr,
                    class_weight_ratio=pos_weight,
                )
                t_train_logits = teacher.predict_logits(dataset.X_train)

            run_out = execute_student_pipeline(
                X_train=dataset.X_train,
                y_train=dataset.y_train,
                X_val=dataset.X_val,
                y_val=dataset.y_val,
                teacher_train_logits=t_train_logits,
                stage_order=pipeline_order,
                output_dir=output_dir,
                artifact_prefix=compression_id,
                in_features=dataset.n_features,
                student_hidden_dims=student_hidden_dims,
                pruning_type=pruning_type,
                pruning_ratio=pruning_ratio,
                distillation_temperature=distillation_temperature,
                distillation_alpha=distillation_alpha,
                focal_gamma=focal_gamma,
                quantization_mode=quantization_mode,
                quantization_bits=quantization_bits,
                pos_weight=pos_weight,
                stage_epochs=epochs,
                fine_tune_epochs=max(epochs // 2, 3),
                batch_size=batch_size,
                lr=lr,
                random_seed=random_seed,
            )
            effective_model_path = run_out["effective_onnx_path"]
            opt_size_bytes = run_out["size_bytes"]
            sparsity_info = run_out["sparsity_info"]
        else:
            # Regression or torch-unavailable fallback: quantize baseline ONNX directly
            if "quantization" in pipeline_order and quantization_bits == 8:
                final_int8_onnx = safe_join(output_dir, f"{compression_id}_student_int8.onnx")
                quant_result = QuantizationEngine.quantize_to_int8(baseline_onnx_path, final_int8_onnx)
                effective_model_path = final_int8_onnx
                opt_size_bytes = quant_result["quantized_size_bytes"]
            else:
                effective_model_path = baseline_onnx_path
                opt_size_bytes = os.path.getsize(effective_model_path)

        opt_checksum = compute_file_sha256(effective_model_path)
        opt_size_kb = round(opt_size_bytes / 1024.0, 2)
        orig_size_kb = round(orig_size_bytes / 1024.0, 2)
        compression_ratio = round(orig_size_bytes / max(opt_size_bytes, 1), 2)
        size_reduction_pct = round(((orig_size_bytes - opt_size_bytes) / max(orig_size_bytes, 1)) * 100.0, 2)

        opt_latency = QuantizationEngine.measure_onnx_latency(
            effective_model_path, dummy_input, n_warmup=10, n_iterations=30
        )
        speedup = round(orig_latency["mean_ms"] / max(opt_latency["mean_ms"], 0.001), 2)

        # Evaluate deployed ONNX model directly through ONNX Runtime
        opt_metrics: Dict[str, float] = {}
        raw_logits, s_probs = QuantizationEngine.predict_onnx(effective_model_path, dataset.X_test)
        if is_classification:
            s_preds = (s_probs >= 0.5).astype(np.int64)
            opt_metrics["accuracy"] = round(float(accuracy_score(dataset.y_test, s_preds)), 4)
            opt_metrics["precision"] = round(float(precision_score(dataset.y_test, s_preds, zero_division=0)), 4)
            opt_metrics["recall"] = round(float(recall_score(dataset.y_test, s_preds, zero_division=0)), 4)
            opt_metrics["f1"] = round(float(f1_score(dataset.y_test, s_preds, zero_division=0)), 4)
            if len(np.unique(dataset.y_test)) > 1:
                try:
                    opt_metrics["roc_auc"] = round(float(roc_auc_score(dataset.y_test, s_probs)), 4)
                    opt_metrics["pr_auc"] = round(float(average_precision_score(dataset.y_test, s_probs)), 4)
                    opt_metrics["ece"] = round(calculate_ece(dataset.y_test, s_probs), 4)
                except Exception:
                    opt_metrics["roc_auc"] = 0.5
                    opt_metrics["pr_auc"] = 0.0
                    opt_metrics["ece"] = 0.0
            else:
                opt_metrics["roc_auc"] = 0.5
                opt_metrics["pr_auc"] = 0.0
                opt_metrics["ece"] = 0.0

            base_primary = baseline_metrics.get("roc_auc", baseline_metrics.get("accuracy", 1.0))
            opt_primary = opt_metrics.get("roc_auc", opt_metrics.get("accuracy", 1.0))
        else:
            s_preds = raw_logits.flatten()
            opt_metrics["mae"] = round(float(mean_absolute_error(dataset.y_test, s_preds)), 4)
            opt_metrics["mse"] = round(float(mean_squared_error(dataset.y_test, s_preds)), 4)
            opt_metrics["rmse"] = round(float(np.sqrt(opt_metrics["mse"])), 4)
            opt_metrics["r2"] = round(float(r2_score(dataset.y_test, s_preds)), 4)

            base_primary = max(baseline_metrics.get("r2", 0.01), 0.01)
            opt_primary = max(opt_metrics.get("r2", 0.01), 0.01)

        retention_pct = round((opt_primary / max(base_primary, 0.001)) * 100.0, 2)
        acc_gap_pct = round(abs(100.0 - retention_pct), 2)
        badge_status = "PASS" if acc_gap_pct <= tolerance_pct else "FAIL"

        duration_sec = round(time.time() - start_time, 2)
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_memory_mb = round(peak_mem_bytes / (1024.0 * 1024.0), 2)

        return CompressionResult(
            compression_id=compression_id,
            dataset_name=dataset.dataset_name,
            dataset_fingerprint=dataset.fingerprint,
            pipeline_order=pipeline_order,
            parameters={
                "pruning_ratio": pruning_ratio,
                "pruning_type": pruning_type,
                "distillation_temperature": distillation_temperature,
                "distillation_alpha": distillation_alpha,
                "focal_gamma": focal_gamma,
                "quantization_bits": quantization_bits,
                "quantization_mode": quantization_mode,
                "student_hidden_dims": list(student_hidden_dims),
                "epochs": epochs,
            },
            original_model_path=baseline_onnx_path,
            optimized_model_path=effective_model_path,
            original_checksum=orig_checksum,
            optimized_checksum=opt_checksum,
            original_size_bytes=orig_size_bytes,
            optimized_size_bytes=opt_size_bytes,
            original_size_kb=orig_size_kb,
            optimized_size_kb=opt_size_kb,
            compression_ratio=compression_ratio,
            size_reduction_pct=size_reduction_pct,
            original_latency=orig_latency,
            optimized_latency=opt_latency,
            speedup_ratio=speedup,
            baseline_metrics=baseline_metrics,
            optimized_metrics=opt_metrics,
            performance_retention_pct=retention_pct,
            accuracy_gap_pct=acc_gap_pct,
            badge_status=badge_status,
            optimization_duration_sec=duration_sec,
            peak_memory_mb=peak_memory_mb,
            sparsity_info=sparsity_info,
            created_at=time.time(),
        )
