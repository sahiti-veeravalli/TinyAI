"""
Knowledge Distillation & Quantization-Aware Fine-Tuning Engine for TinyAI.

Implements Paper Section IV-B (Eq. 3) & Section IV-E:
1. Temperature-scaled two-class KL-divergence distillation loss:
   L_KD = (1 - lambda) * L_CE(y, p_s) + lambda * T^2 * KL(p_t^T || p_s^T)
   using two-class logit representation [0, z] so tree probabilities mapped to
   [0, ln(p/(1-p))] match softmax at T=1.
2. Quantization-Aware Training (QAT) via Straight-Through Estimator (STE)
   weight fake-quantization (`STEQuantLinear`), enabling any permutation of
   {KD, PRUNE, QUANTIZE} to be valid and distinct.
3. Fine-tuning (`fine_tune`) that preserves physically pruned student architectures.
"""

import os
from typing import Dict, Any, Optional, Callable, Tuple, Union
import numpy as np
from sklearn.metrics import roc_auc_score

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class STEQuantLinear(nn.Linear):
        """
        Linear layer with optional Straight-Through Estimator (STE) per-channel
        symmetric INT8 weight fake-quantization for QAT stages.
        """

        def __init__(self, in_features: int, out_features: int, bias: bool = True):
            super().__init__(in_features, out_features, bias=bias)
            self.qat_enabled: bool = False
            self.exporting_onnx: bool = False

        def forward(self, input: torch.Tensor) -> torch.Tensor:
            if self.qat_enabled and not self.exporting_onnx:
                w = self.weight
                max_val = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
                scale = max_val / 127.0
                w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
                # Straight-Through Estimator (STE): forward uses quantized weights, backward flows to FP32
                w_eff = w + (w_q - w).detach()
                return F.linear(input, w_eff, self.bias)
            return F.linear(input, self.weight, self.bias)


class CompactStudentMLP(nn.Module if HAS_TORCH else object):
    """
    Compact edge student MLP architecture.
    Configurable hidden dimensions (default (32, 16)) using ReLU/SiLU and STE-capable Linear layers.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: Tuple[int, ...] = (32, 16),
        activation: str = "relu",
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for CompactStudentMLP")
        super().__init__()
        self.in_features = in_features
        self.hidden_dims = tuple(hidden_dims)
        self.activation_name = activation
        layers = []
        curr = in_features
        for h in self.hidden_dims:
            layers.append(STEQuantLinear(curr, h))
            layers.append(nn.ReLU() if activation == "relu" else nn.SiLU())
            curr = h
        layers.append(STEQuantLinear(curr, 1))
        self.network = nn.Sequential(*layers)

    def set_qat(self, enabled: bool = True) -> None:
        """Enables or disables STE fake-quantization from the current stage onward."""
        for m in self.modules():
            if isinstance(m, STEQuantLinear):
                m.qat_enabled = enabled

    def set_exporting(self, exporting: bool = True) -> None:
        for m in self.modules():
            if isinstance(m, STEQuantLinear):
                m.exporting_onnx = exporting

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def distillation_loss_fn(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 3.0,
    alpha: float = 0.65,
    pos_weight: float = 1.0,
    gamma: float = 0.0,
) -> torch.Tensor:
    """
    Paper Eq. 3 Knowledge Distillation Objective:
        L_KD = (1 - lambda) * L_CE(y, p_s) + lambda * T^2 * KL(p_t^T || p_s^T)
    where `alpha` corresponds to lambda in [0, 1].
    Supports 1D scalar teacher logits z_t (mapped to [0, z_t]) or 2D two-class logits [0, z_t].
    Optional `gamma > 0` applies focal modulation to the hard cross-entropy term.
    """
    t = max(float(temperature), 1e-3)
    lam = min(max(float(alpha), 0.0), 1.0)

    # Two-class logit formulation [0, z]
    z_s_2 = torch.stack([torch.zeros_like(student_logits), student_logits], dim=-1)
    if teacher_logits.ndim == 2 and teacher_logits.shape[-1] == 2:
        z_t_2 = teacher_logits
    else:
        z_t_2 = torch.stack([torch.zeros_like(teacher_logits), teacher_logits], dim=-1)

    p_t_T = torch.softmax(z_t_2 / t, dim=-1)
    log_p_s_T = torch.log_softmax(z_s_2 / t, dim=-1)
    kl_loss = F.kl_div(log_p_s_T, p_t_T, reduction="batchmean") * (t ** 2)

    pw = torch.tensor(float(pos_weight), device=student_logits.device, dtype=student_logits.dtype)
    bce = F.binary_cross_entropy_with_logits(student_logits, targets, pos_weight=pw, reduction="none")
    if gamma > 0.0:
        p_pred = torch.sigmoid(student_logits)
        p_t_target = targets * p_pred + (1.0 - targets) * (1.0 - p_pred)
        focal_weight = torch.pow((1.0 - p_t_target).clamp(min=1e-7), gamma)
        hard_loss = (focal_weight * bce).mean()
    else:
        hard_loss = bce.mean()

    return (1.0 - lam) * hard_loss + lam * kl_loss


class DistillationEngine:
    """Coordinates training, distillation, and fine-tuning of compact edge student MLPs."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: Tuple[int, ...] = (32, 16),
        activation: str = "relu",
        random_seed: int = 42,
    ):
        self.in_features = in_features
        self.hidden_dims = tuple(hidden_dims)
        self.activation = activation
        self.random_seed = random_seed
        self.student: Optional[CompactStudentMLP] = None
        self.device = torch.device("cpu") if HAS_TORCH else "cpu"

    def init_student(self) -> CompactStudentMLP:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required.")
        torch.manual_seed(self.random_seed)
        self.student = CompactStudentMLP(
            self.in_features, hidden_dims=self.hidden_dims, activation=self.activation
        ).to(self.device)
        return self.student

    def fit_supervised(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        pos_weight: float = 1.0,
        epochs: int = 12,
        batch_size: int = 128,
        lr: float = 2e-3,
        reinit: bool = True,
    ) -> Dict[str, Any]:
        """Trains or fine-tunes the student with supervised BCE loss only (alpha=0)."""
        dummy_teacher_logits = np.zeros(len(y_train), dtype=np.float32)
        return self.distill(
            X_train=X_train,
            teacher_train_logits=dummy_teacher_logits,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            temperature=1.0,
            alpha=0.0,
            pos_weight=pos_weight,
            gamma=0.0,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            reinit=reinit,
        )

    def distill(
        self,
        X_train: np.ndarray,
        teacher_train_logits: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        temperature: float = 3.5,
        alpha: float = 0.70,
        pos_weight: float = 1.0,
        gamma: float = 0.0,
        epochs: int = 12,
        batch_size: int = 128,
        lr: float = 2e-3,
        reinit: bool = True,
        progress_cb: Optional[Callable[[int, int, float, float], None]] = None,
    ) -> Dict[str, Any]:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required.")

        if reinit or self.student is None:
            self.init_student()

        optimizer = optim.AdamW(self.student.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        t_logits_arr = np.asarray(teacher_train_logits, dtype=np.float32)
        X_t = torch.from_numpy(X_train).float().to(self.device)
        t_t = torch.from_numpy(t_logits_arr).float().to(self.device)
        y_t = torch.from_numpy(y_train).float().to(self.device)
        n_rows = X_t.shape[0]
        g = torch.Generator().manual_seed(self.random_seed)

        history = []
        val_auc = 0.5
        for epoch in range(1, epochs + 1):
            self.student.train()
            total_loss = 0.0
            perm = torch.randperm(n_rows, generator=g).to(self.device)
            for start in range(0, n_rows, batch_size):
                idx = perm[start:start + batch_size]
                bx = X_t[idx]
                bt_logits = t_t[idx]
                by = y_t[idx]
                optimizer.zero_grad(set_to_none=True)
                bs_logits = self.student(bx)
                loss = distillation_loss_fn(
                    bs_logits,
                    bt_logits,
                    by,
                    temperature=temperature,
                    alpha=alpha,
                    pos_weight=pos_weight,
                    gamma=gamma,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(by)
            scheduler.step()

            val_probs = self.predict_proba(X_val)
            val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
            val_loss = total_loss / max(n_rows, 1)

            history.append({"epoch": epoch, "loss": val_loss, "val_auc": val_auc})
            if progress_cb:
                progress_cb(epoch, epochs, val_loss, val_auc)

        return {"history": history, "final_val_auc": val_auc}

    def fine_tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        teacher_train_logits: Optional[np.ndarray] = None,
        temperature: float = 3.0,
        alpha: float = 0.0,
        pos_weight: float = 1.0,
        gamma: float = 0.0,
        epochs: int = 5,
        batch_size: int = 128,
        lr: float = 1e-3,
    ) -> Dict[str, Any]:
        """Fine-tunes the current (possibly pruned/QAT) student without reinitializing weights."""
        if self.student is None:
            raise RuntimeError("Cannot fine-tune before student is initialized.")
        t_logits = (
            teacher_train_logits
            if teacher_train_logits is not None
            else np.zeros(len(y_train), dtype=np.float32)
        )
        eff_alpha = alpha if teacher_train_logits is not None else 0.0
        return self.distill(
            X_train=X_train,
            teacher_train_logits=t_logits,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            temperature=temperature,
            alpha=eff_alpha,
            pos_weight=pos_weight,
            gamma=gamma,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            reinit=False,
        )

    def enable_qat(self, enabled: bool = True) -> None:
        if self.student is not None:
            self.student.set_qat(enabled)

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.student is None or not HAS_TORCH:
            raise RuntimeError("Student model not trained.")
        self.student.eval()
        with torch.no_grad():
            tensor_x = torch.from_numpy(X).float().to(self.device)
            return self.student(tensor_x).cpu().numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_logits(X)
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))).astype(np.float32)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def export_onnx(self, output_path: str) -> str:
        """Exports current student architecture cleanly to ONNX format."""
        if not HAS_TORCH or self.student is None:
            raise RuntimeError("Student model not trained.")
        self.student.eval()
        self.student.set_exporting(True)
        try:
            dummy_input = torch.randn(1, self.in_features, dtype=torch.float32, device=self.device)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            torch.onnx.export(
                self.student,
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
        finally:
            self.student.set_exporting(False)
        return output_path
