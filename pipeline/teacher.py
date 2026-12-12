"""
Teacher Model Training & Probability-to-Logit Interface for TinyAI.

Supports:
1. High-capacity LightGBM / XGBoost GBDT teacher (paper Section IV-B & V-C)
2. PyTorch Tabular Deep MLP with residual skip connections (mlp_resnet)
3. Size-matched GBDT baseline (B7): truncates the same GBDT teacher to the
   largest number of trees whose serialized model fits within B_max.
4. Explicit, justified probability-to-logit transformation for tree ensembles:
   maps probability p in (0, 1) to two-class logit vector [0, ln(p / (1 - p))],
   which reproduces p under softmax at temperature T = 1.
"""

import os
import time
from typing import Dict, Any, Optional, Callable, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def prob_to_scalar_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Maps calibrated binary probability p in [0, 1] to scalar logit ln(p / (1 - p)).
    Clipped symmetrically to [eps, 1 - eps] for numerical stability.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def prob_to_two_class_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Maps teacher probability p to two-class logit vector [0, ln(p / (1 - p))],
    which reproduces [1 - p, p] under softmax at T = 1 (Section IV-B).
    """
    z = prob_to_scalar_logit(probs, eps=eps)
    zeros = np.zeros_like(z, dtype=np.float32)
    return np.stack([zeros, z], axis=-1)


class TabularMLPTeacher(nn.Module if HAS_TORCH else object):
    """
    High-capacity Tabular Deep MLP with residual blocks.
    Represents a neural teacher baseline when GBDT is not used.
    """

    def __init__(self, in_features: int, hidden_dims: Tuple[int, ...] = (256, 128, 64), dropout: float = 0.2):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for TabularMLPTeacher")
        super().__init__()
        self.in_features = in_features

        self.fc1 = nn.Linear(in_features, hidden_dims[0])
        self.ln1 = nn.LayerNorm(hidden_dims[0])
        self.act1 = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.ln2 = nn.LayerNorm(hidden_dims[1])
        self.act2 = nn.SiLU()
        self.drop2 = nn.Dropout(dropout)
        self.res_proj = nn.Linear(hidden_dims[0], hidden_dims[1]) if hidden_dims[0] != hidden_dims[1] else nn.Identity()

        self.fc3 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.ln3 = nn.LayerNorm(hidden_dims[2])
        self.act3 = nn.SiLU()

        self.head = nn.Linear(hidden_dims[2], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.drop1(self.act1(self.ln1(self.fc1(x))))
        h2 = self.drop2(self.act2(self.ln2(self.fc2(h1)))) + self.res_proj(h1)
        h3 = self.act3(self.ln3(self.fc3(h2)))
        logits = self.head(h3)
        return logits.squeeze(-1)


class TeacherPipeline:
    """Trains, evaluates, and exports the teacher model (MLP, LightGBM, or XGBoost)."""

    def __init__(
        self,
        in_features: int,
        model_type: str = "mlp_resnet",
        hidden_dims: Tuple[int, ...] = (256, 128, 64),
        random_seed: int = 42,
    ):
        self.in_features = in_features
        self.model_type = model_type.lower()
        self.hidden_dims = hidden_dims
        self.random_seed = random_seed
        self.model: Optional[Any] = None
        self.device = torch.device("cpu") if HAS_TORCH else "cpu"
        self.logit_interface_note: str = ""

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 15,
        batch_size: int = 128,
        lr: float = 1e-3,
        class_weight_ratio: float = 1.0,
        n_estimators: int = 200,
        max_depth: int = 6,
        num_leaves: int = 31,
        progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
    ) -> Dict[str, Any]:
        if self.model_type in ("lightgbm", "gbdt"):
            if not HAS_LIGHTGBM:
                raise RuntimeError("lightgbm is required for LightGBM teacher.")
            self.model = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=0.05,
                num_leaves=num_leaves,
                max_depth=max_depth,
                scale_pos_weight=class_weight_ratio if class_weight_ratio > 1.0 else 1.0,
                random_state=self.random_seed,
                n_jobs=1,
                num_threads=1,
                verbose=-1,
            )
            self.model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
            self.logit_interface_note = (
                "LightGBM probabilities p are mapped to two-class logits [0, ln(p/(1-p))] "
                "reproducing p under softmax at T=1."
            )
            val_probs = self.predict_proba(X_val)
            val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
            best_iter = getattr(self.model, "best_iteration_", None) or n_estimators
            return {
                "history": [{"epoch": int(best_iter), "loss": 0.0, "val_auc": val_auc}],
                "final_val_auc": val_auc,
                "n_trees": int(best_iter),
            }

        elif self.model_type == "xgboost":
            if not HAS_XGBOOST:
                raise RuntimeError("xgboost is required for XGBoost teacher.")
            self.model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                learning_rate=0.05,
                max_depth=max_depth,
                scale_pos_weight=class_weight_ratio if class_weight_ratio > 1.0 else 1.0,
                random_state=self.random_seed,
                n_jobs=1,
                eval_metric="logloss",
                early_stopping_rounds=25,
            )
            self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            self.logit_interface_note = (
                "XGBoost probabilities p are mapped to two-class logits [0, ln(p/(1-p))] "
                "reproducing p under softmax at T=1."
            )
            val_probs = self.predict_proba(X_val)
            val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
            best_iter = getattr(self.model, "best_iteration", None)
            n_trees = int(best_iter + 1) if best_iter is not None else n_estimators
            return {
                "history": [{"epoch": n_trees, "loss": 0.0, "val_auc": val_auc}],
                "final_val_auc": val_auc,
                "n_trees": n_trees,
            }

        else:
            if not HAS_TORCH:
                raise RuntimeError("PyTorch is not yet loaded in environment.")
            torch.manual_seed(self.random_seed)
            self.model = TabularMLPTeacher(self.in_features, hidden_dims=self.hidden_dims).to(self.device)
            self.logit_interface_note = "Native neural scalar logit z mapped to two-class vector [0, z]."

            pos_weight = torch.tensor([class_weight_ratio], device=self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

            train_ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).float())
            g = torch.Generator().manual_seed(self.random_seed)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

            history = []
            val_auc = 0.5
            for epoch in range(1, epochs + 1):
                self.model.train()
                total_loss = 0.0
                for batch_x, batch_y in train_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    optimizer.zero_grad()
                    logits = self.model(batch_x)
                    loss = criterion(logits, batch_y)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    total_loss += loss.item() * len(batch_y)
                scheduler.step()

                val_probs = self.predict_proba(X_val)
                val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
                val_loss = total_loss / max(len(X_train), 1)

                history.append({"epoch": epoch, "loss": val_loss, "val_auc": val_auc})
                if progress_cb:
                    progress_cb(epoch, epochs, val_loss, val_auc)

            return {"history": history, "final_val_auc": val_auc}

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        """Returns scalar logits ln(p/(1-p)) for GBDT or native output logit for MLP."""
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        if self.model_type in ("lightgbm", "gbdt", "xgboost"):
            probs = self.predict_proba(X)
            return prob_to_scalar_logit(probs)
        self.model.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(X).float().to(self.device)
            return self.model(tensor_x).cpu().numpy()

    def predict_two_class_logits(self, X: np.ndarray) -> np.ndarray:
        """Returns two-class logit vectors [0, z] for distillation."""
        z = self.predict_logits(X)
        return np.stack([np.zeros_like(z, dtype=np.float32), z.astype(np.float32)], axis=-1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        if self.model_type in ("lightgbm", "gbdt", "xgboost"):
            probs = self.model.predict_proba(X)
            return probs[:, 1].astype(np.float32) if probs.ndim == 2 and probs.shape[1] >= 2 else probs.flatten().astype(np.float32)
        logits = self.predict_logits(X)
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))).astype(np.float32)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def save_native_artifact(self, output_path: str) -> int:
        """Serializes native teacher artifact (LightGBM text / XGBoost JSON / PyTorch ONNX) and returns byte size."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if self.model_type in ("lightgbm", "gbdt"):
            self.model.booster_.save_model(output_path)
            return os.path.getsize(output_path)
        elif self.model_type == "xgboost":
            self.model.save_model(output_path)
            return os.path.getsize(output_path)
        else:
            self.export_onnx(output_path)
            return os.path.getsize(output_path)

    def export_onnx(self, output_path: str) -> str:
        """Exports PyTorch teacher to standard ONNX format."""
        if not HAS_TORCH or self.model is None:
            raise RuntimeError("Model not trained or torch missing.")
        if self.model_type in ("lightgbm", "gbdt", "xgboost"):
            raise RuntimeError("Use save_native_artifact for tree-ensemble teachers.")
        self.model.eval()
        dummy_input = torch.randn(1, self.in_features, dtype=torch.float32, device=self.device)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            dynamo=False,
        )
        return output_path

    def measure_native_latency(
        self,
        dummy_sample: np.ndarray,
        n_warmup: int = 50,
        n_iterations: int = 500,
    ) -> Dict[str, float]:
        """Measures single-sample single-thread inference latency for native GBDT teachers."""
        if dummy_sample.ndim == 1:
            dummy_sample = dummy_sample.reshape(1, -1)
        sample = dummy_sample.astype(np.float32)

        for _ in range(n_warmup):
            _ = self.predict_proba(sample)

        latencies = []
        for _ in range(n_iterations):
            t0 = time.perf_counter()
            _ = self.predict_proba(sample)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

        arr = np.array(latencies)
        return {
            "mean_ms": round(float(np.mean(arr)), 4),
            "p50_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
            "throughput_qps": round(float(1000.0 / max(np.mean(arr), 0.0001)), 1),
            "n_warmup": n_warmup,
            "n_iterations": n_iterations,
            "batch_size": 1,
            "threads": 1,
        }

    def get_size_bytes(self) -> int:
        if self.model is None:
            return 0
        if self.model_type in ("lightgbm", "gbdt"):
            return len(self.model.booster_.model_to_string().encode("utf-8"))
        if self.model_type == "xgboost":
            return len(self.model.get_booster().save_raw(raw_format="json"))
        return sum(p.numel() * p.element_size() for p in self.model.parameters())

    def get_param_count(self) -> int:
        if self.model is None:
            return 0
        if self.model_type in ("lightgbm", "gbdt"):
            dump = self.model.booster_.dump_model()
            return sum(len(t.get("tree_structure", {})) for t in dump.get("tree_info", []))
        if self.model_type == "xgboost":
            return int(self.model.get_booster().num_boosted_rounds())
        return sum(p.numel() for p in self.model.parameters())


def train_size_matched_gbdt(
    teacher: TeacherPipeline,
    X_val: np.ndarray,
    b_max_bytes: int,
    artifact_path: str,
) -> Dict[str, Any]:
    """
    Baseline B7: Truncates a fitted LightGBM teacher to the largest number of trees
    whose serialized model fits within `b_max_bytes`.
    Returns truncated booster wrapper, serialized size, tree count, and feasibility flag.
    """
    if teacher.model_type not in ("lightgbm", "gbdt") or not HAS_LIGHTGBM:
        raise RuntimeError("Size-matched GBDT truncation requires a fitted LightGBM teacher.")

    booster = teacher.model.booster_
    total_trees = booster.num_trees()
    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)

    # Binary search largest k in [1, total_trees] such that serialized model <= b_max_bytes
    best_k = 0
    lo, hi = 1, total_trees
    while lo <= hi:
        mid = (lo + hi) // 2
        booster.save_model(artifact_path, num_iteration=mid)
        sz = os.path.getsize(artifact_path)
        if sz <= b_max_bytes:
            best_k = mid
            lo = mid + 1
        else:
            hi = mid - 1

    final_k = max(best_k, 1)
    booster.save_model(artifact_path, num_iteration=final_k)
    actual_size = os.path.getsize(artifact_path)
    sub_booster = lgb.Booster(model_file=artifact_path)

    return {
        "booster": sub_booster,
        "n_trees": final_k,
        "total_teacher_trees": total_trees,
        "size_bytes": actual_size,
        "feasible_size": actual_size <= b_max_bytes,
        "artifact_path": artifact_path,
    }
