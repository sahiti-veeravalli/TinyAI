"""
Quantization, ONNX Evaluation, and Edge Runtime Profiling Engine for TinyAI.

Implements Paper Section IV-D & Section V-D:
1. Dynamic INT8 quantization via onnxruntime.quantization.quantize_dynamic
2. Static INT8 quantization via onnxruntime.quantization.quantize_static using a
   CalibrationDataReader fed strictly from training/calibration data (never val/test)
3. Direct ONNX Runtime prediction (`predict_onnx`) so quantized models are always
   evaluated through the actual deployed ONNX graph rather than FP32 PyTorch weights
4. ONNX operator coverage & FP32 fallback audit (`inspect_onnx_operators`)
5. Standardized latency, throughput, and peak memory profiling
   (batch_size=1, intra_op_num_threads=1, warmup + repeated timed inferences)
"""

import os
import subprocess
import sys
import json
import time
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_dynamic,
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
)

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class TabularCalibrationDataReader(CalibrationDataReader):
    """CalibrationDataReader fed strictly from training/calibration split batches."""

    def __init__(self, input_name: str, X_calib: np.ndarray, batch_size: int = 64, max_samples: int = 512):
        self.input_name = input_name
        X_sub = np.asarray(X_calib[:max_samples], dtype=np.float32)
        self.batches = [
            {self.input_name: X_sub[i: i + batch_size]}
            for i in range(0, len(X_sub), batch_size)
        ]
        self._iter = iter(self.batches)

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self.batches)


class QuantizationEngine:
    """Manages INT8 quantization, operator fallback inspection, and ONNX benchmarking."""

    @staticmethod
    def inspect_onnx_operators(onnx_path: str) -> Dict[str, Any]:
        """
        Inspects ONNX graph operators to verify quantized vs FP32 fallback operators.
        """
        if not os.path.exists(onnx_path):
            return {"valid": False, "error": f"File not found: {onnx_path}", "op_counts": {}}

        try:
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            op_counts: Dict[str, int] = {}
            for node in model.graph.node:
                op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

            quant_ops = {
                "QLinearMatMul", "MatMulInteger", "DynamicQuantizeLinear",
                "QuantizeLinear", "DequantizeLinear", "QLinearAdd", "QGemm",
            }
            float_compute_ops = {"MatMul", "Gemm", "Conv"}

            total_ops = sum(op_counts.values())
            int8_op_count = sum(cnt for op, cnt in op_counts.items() if op in quant_ops)
            fp_fallback_ops = {op: cnt for op, cnt in op_counts.items() if op in float_compute_ops}
            return {
                "valid": True,
                "error": None,
                "total_ops": total_ops,
                "int8_op_count": int8_op_count,
                "fp_fallback_ops": fp_fallback_ops,
                "has_int8_ops": int8_op_count > 0,
                "op_counts": op_counts,
                "opset_version": int(model.opset_import[0].version) if model.opset_import else None,
            }
        except Exception as e:
            return {"valid": False, "error": str(e), "op_counts": {}}

    @staticmethod
    def quantize_to_int8(
        input_onnx_path: str,
        output_onnx_path: str,
        weight_type: QuantType = QuantType.QInt8,
        mode: str = "dynamic",
        calibration_data: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Quantizes an exported FP32 ONNX model to INT8 using dynamic or static mode.
        Records quantization errors, operator coverage, and exact byte sizes.
        """
        os.makedirs(os.path.dirname(output_onnx_path), exist_ok=True)
        if not os.path.exists(input_onnx_path):
            raise FileNotFoundError(f"Input ONNX file not found: {input_onnx_path}")

        orig_size = os.path.getsize(input_onnx_path)
        quant_error = None

        try:
            if mode == "static":
                if calibration_data is None or len(calibration_data) == 0:
                    raise ValueError("Static INT8 quantization requires training/calibration data.")
                sess = ort.InferenceSession(input_onnx_path, providers=["CPUExecutionProvider"])
                input_name = sess.get_inputs()[0].name
                reader = TabularCalibrationDataReader(input_name=input_name, X_calib=calibration_data)
                quantize_static(
                    model_input=input_onnx_path,
                    model_output=output_onnx_path,
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    per_channel=True,
                    reduce_range=False,
                    activation_type=QuantType.QUInt8,
                    weight_type=weight_type,
                )
            else:
                quantize_dynamic(
                    model_input=input_onnx_path,
                    model_output=output_onnx_path,
                    weight_type=weight_type,
                    per_channel=True,
                    reduce_range=False,
                )
        except Exception as e:
            quant_error = str(e)
            raise RuntimeError(f"ONNX {mode} INT8 quantization failed: {quant_error}") from e

        quant_size = os.path.getsize(output_onnx_path)
        compression_ratio = float(orig_size / max(quant_size, 1))
        op_report = QuantizationEngine.inspect_onnx_operators(output_onnx_path)

        return {
            "mode": mode,
            "original_size_bytes": orig_size,
            "quantized_size_bytes": quant_size,
            "original_size_kb": round(orig_size / 1024, 2),
            "quantized_size_kb": round(quant_size / 1024, 2),
            "compression_ratio": round(compression_ratio, 2),
            "bit_width": 8,
            "output_path": output_onnx_path,
            "operator_report": op_report,
            "quantization_error": quant_error,
        }

    @staticmethod
    def _create_cpu_session(onnx_model_path: str, intra_op_threads: int = 1) -> ort.InferenceSession:
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.intra_op_num_threads = intra_op_threads
        session_options.inter_op_num_threads = 1
        return ort.InferenceSession(onnx_model_path, session_options, providers=["CPUExecutionProvider"])

    @staticmethod
    def predict_onnx(
        onnx_model_path: str,
        X: np.ndarray,
        intra_op_threads: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Runs actual ONNX Runtime inference on X and returns (logits_or_scores, positive_probabilities).
        Works for both neural student ONNX graphs and skl2onnx classifiers.
        """
        session = QuantizationEngine._create_cpu_session(onnx_model_path, intra_op_threads=intra_op_threads)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: np.asarray(X, dtype=np.float32)})

        # Case 1: skl2onnx ZipMap probabilities as outputs[1] (list of dicts or ndarray)
        if len(outputs) > 1:
            prob_out = outputs[1]
            if isinstance(prob_out, list) and len(prob_out) > 0 and isinstance(prob_out[0], dict):
                probs = np.array([float(d.get(1, list(d.values())[-1])) for d in prob_out], dtype=np.float32)
                clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
                logits = np.log(clipped / (1.0 - clipped)).astype(np.float32)
                return logits, probs
            elif isinstance(prob_out, np.ndarray) and prob_out.ndim == 2 and prob_out.shape[1] >= 2:
                probs = prob_out[:, 1].astype(np.float32)
                clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
                logits = np.log(clipped / (1.0 - clipped)).astype(np.float32)
                return logits, probs

        raw = np.asarray(outputs[0])
        if raw.ndim == 2 and raw.shape[1] == 2:
            # Two-class logits -> softmax positive class probability
            z_diff = raw[:, 1] - raw[:, 0]
            probs = (1.0 / (1.0 + np.exp(-np.clip(z_diff, -35.0, 35.0)))).astype(np.float32)
            return z_diff.astype(np.float32), probs

        logits = raw.reshape(-1).astype(np.float32)
        probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))).astype(np.float32)
        return logits, probs

    @staticmethod
    def measure_onnx_latency(
        onnx_model_path: str,
        dummy_sample: np.ndarray,
        n_warmup: int = 20,
        n_iterations: int = 100,
        measure_fresh_rss: bool = False,
    ) -> Dict[str, Any]:
        """
        Measures single-sample (batch_size=1), single-thread ONNX Runtime CPU latency,
        cold-start session load time, and resident memory.
        """
        t_load_start = time.perf_counter()
        session = QuantizationEngine._create_cpu_session(onnx_model_path, intra_op_threads=1)
        cold_start_ms = (time.perf_counter() - t_load_start) * 1000.0
        input_name = session.get_inputs()[0].name

        sample = np.asarray(dummy_sample, dtype=np.float32)
        if sample.ndim == 1:
            sample = sample.reshape(1, -1)
        elif sample.shape[0] > 1:
            sample = sample[:1]

        for _ in range(n_warmup):
            _ = session.run(None, {input_name: sample})

        latencies = []
        for _ in range(n_iterations):
            start = time.perf_counter()
            _ = session.run(None, {input_name: sample})
            end = time.perf_counter()
            latencies.append((end - start) * 1000.0)

        arr = np.array(latencies, dtype=np.float64)
        mean_ms = float(np.mean(arr))

        peak_rss_mb = None
        memory_tool = "psutil_process_rss" if HAS_PSUTIL else "unavailable"
        if measure_fresh_rss:
            fresh = QuantizationEngine.measure_fresh_process_memory(onnx_model_path, sample)
            if fresh is not None:
                peak_rss_mb = fresh["peak_rss_mb"]
                memory_tool = fresh["memory_tool"]
        if peak_rss_mb is None and HAS_PSUTIL:
            peak_rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)

        return {
            "mean_ms": round(mean_ms, 4),
            "p50_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
            "cold_start_ms": round(float(cold_start_ms), 3),
            "throughput_qps": round(float(1000.0 / max(mean_ms, 0.0001)), 1),
            "peak_rss_mb": peak_rss_mb,
            "memory_tool": memory_tool,
            "runtime": f"onnxruntime-{ort.__version__}",
            "provider": "CPUExecutionProvider",
            "batch_size": 1,
            "threads": 1,
            "n_warmup": n_warmup,
            "n_iterations": n_iterations,
        }

    @staticmethod
    def measure_fresh_process_memory(onnx_model_path: str, sample: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Measures peak resident set size (RSS) of a fresh isolated Python + ONNX Runtime
        inference process (Paper Section V-E: includes runtime overhead).
        """
        if not HAS_PSUTIL:
            return None
        code = (
            "import os, json, psutil, numpy as np, onnxruntime as ort; "
            "opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; "
            f"sess = ort.InferenceSession({onnx_model_path!r}, opts, providers=['CPUExecutionProvider']); "
            "inp = sess.get_inputs()[0].name; "
            f"x = np.zeros((1, {int(sample.shape[1])}), dtype=np.float32); "
            "sess.run(None, {inp: x}); "
            "rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0); "
            "print(json.dumps({'peak_rss_mb': round(rss, 2)}))"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            data["memory_tool"] = "psutil_fresh_subprocess_rss"
            return data
        except Exception:
            return None
