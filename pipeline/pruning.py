"""
Pruning Engine for TinyAI.

Supports:
1. Physical Structured Neuron/Unit Removal (`prune_structured_neurons`):
   Removes low-importance hidden units from MLP layers and physically rebuilds
   smaller dense nn.Linear tensors (both output rows of layer l and input
   columns of layer l+1), updating model.hidden_dims. Does NOT report zero-masking
   as structured dimension reduction (Paper Section IV-C).
2. Unstructured L1 Magnitude Pruning (`prune_unstructured_magnitude`):
   Explicitly labeled unstructured weight zeroing for comparison/backwards compatibility.
3. Exact parameter count, nonzero count, and sparsity accounting.
"""

from typing import Dict, Any, List, Tuple
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.utils.prune as prune
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def calculate_model_sparsity(model: Any) -> Dict[str, Any]:
    """Computes exact parameter count, nonzero count, and weight sparsity."""
    if not HAS_TORCH:
        return {
            "global_sparsity": 0.0,
            "total_params": 0,
            "nonzero_params": 0,
            "zero_params": 0,
            "hidden_dims": [],
        }

    total_params = 0
    zero_params = 0
    all_param_count = sum(int(p.numel()) for p in model.parameters())
    all_nonzero_count = sum(int(torch.count_nonzero(p.data).item()) for p in model.parameters())
    layer_sparsity: Dict[str, float] = {}
    hidden_dims: List[int] = []

    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    for idx, (name, module) in enumerate(
        [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    ):
        weight = module.weight.data
        zeros = int(torch.sum(weight == 0).item())
        total = int(weight.numel())
        total_params += total
        zero_params += zeros
        layer_sparsity[name] = float(zeros / max(total, 1))
        if idx < len(linear_layers) - 1:
            hidden_dims.append(int(module.out_features))

    global_sparsity = float(zero_params / max(total_params, 1))
    return {
        "global_sparsity": round(global_sparsity, 4),
        "total_params": all_param_count,
        "nonzero_params": all_nonzero_count,
        "weight_elements": total_params,
        "zero_params": zero_params,
        "hidden_dims": hidden_dims,
        "layer_sparsity": layer_sparsity,
    }


def _copy_linear_slice(
    src_layer: nn.Linear,
    keep_out_idx: torch.Tensor = None,
    keep_in_idx: torch.Tensor = None,
) -> nn.Linear:
    """Creates a physically smaller nn.Linear copying selected rows/columns and QAT state."""
    w = src_layer.weight.data
    b = src_layer.bias.data if src_layer.bias is not None else None

    if keep_out_idx is not None:
        w = w[keep_out_idx, :]
        if b is not None:
            b = b[keep_out_idx]
    if keep_in_idx is not None:
        w = w[:, keep_in_idx]

    out_f, in_f = w.shape
    new_layer = type(src_layer)(in_f, out_f, bias=(b is not None))
    new_layer.weight.data.copy_(w.clone())
    if b is not None and new_layer.bias is not None:
        new_layer.bias.data.copy_(b.clone())
    if hasattr(src_layer, "qat_enabled") and hasattr(new_layer, "qat_enabled"):
        new_layer.qat_enabled = src_layer.qat_enabled
    return new_layer


def prune_structured_neurons(
    model: Any,
    pruning_ratio: float = 0.25,
    min_units: int = 4,
) -> Dict[str, Any]:
    """
    Physical structured neuron/unit pruning for sequential MLP networks.
    Computes L1 importance per hidden unit, physically removes the lowest-importance
    output rows from hidden Linear[l] and matching input columns from Linear[l+1],
    and rebuilds `model.network` with reduced tensor dimensions.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for pruning.")

    before_stats = calculate_model_sparsity(model)
    if pruning_ratio <= 0.0:
        before_stats["pruning_mode"] = "structured_physical"
        before_stats["original_params"] = before_stats["total_params"]
        before_stats["retained_params"] = before_stats["total_params"]
        return before_stats

    pruning_ratio = min(max(float(pruning_ratio), 0.0), 0.85)
    if not hasattr(model, "network") or not isinstance(model.network, nn.Sequential):
        raise ValueError("Structured physical pruning requires `model.network` to be nn.Sequential.")

    modules = list(model.network.children())
    linear_positions = [i for i, m in enumerate(modules) if isinstance(m, nn.Linear)]

    if len(linear_positions) < 2:
        before_stats["pruning_mode"] = "structured_physical"
        before_stats["original_params"] = before_stats["total_params"]
        before_stats["retained_params"] = before_stats["total_params"]
        return before_stats

    # Prune every hidden Linear layer (all except final output layer)
    removed_per_layer: List[int] = []
    retained_hidden_dims: List[int] = []

    for pos_idx in range(len(linear_positions) - 1):
        curr_pos = linear_positions[pos_idx]
        next_pos = linear_positions[pos_idx + 1]
        curr_linear: nn.Linear = modules[curr_pos]
        next_linear: nn.Linear = modules[next_pos]

        out_f = curr_linear.out_features
        target_keep = max(min_units, int(round(out_f * (1.0 - pruning_ratio))))
        target_keep = min(target_keep, out_f)

        if target_keep < out_f:
            # Importance score: L1 norm of outgoing row + incoming column impact
            row_l1 = torch.norm(curr_linear.weight.data, p=1, dim=1)
            col_l1 = torch.norm(next_linear.weight.data, p=1, dim=0)
            importance = row_l1 * col_l1
            _, top_idx = torch.topk(importance, k=target_keep, largest=True)
            keep_idx, _ = torch.sort(top_idx)

            modules[curr_pos] = _copy_linear_slice(curr_linear, keep_out_idx=keep_idx)
            modules[next_pos] = _copy_linear_slice(next_linear, keep_in_idx=keep_idx)
            removed_per_layer.append(out_f - target_keep)
            retained_hidden_dims.append(target_keep)
        else:
            removed_per_layer.append(0)
            retained_hidden_dims.append(out_f)

    model.network = nn.Sequential(*modules)
    if hasattr(model, "hidden_dims"):
        model.hidden_dims = tuple(retained_hidden_dims)

    after_stats = calculate_model_sparsity(model)
    after_stats["pruning_mode"] = "structured_physical"
    after_stats["original_params"] = before_stats["total_params"]
    after_stats["retained_params"] = after_stats["total_params"]
    after_stats["removed_units_per_layer"] = removed_per_layer
    after_stats["retained_hidden_dims"] = retained_hidden_dims
    return after_stats


def prune_unstructured_magnitude(model: Any, pruning_ratio: float = 0.40) -> Dict[str, Any]:
    """
    Applies L1-norm unstructured pruning to all Linear layers in the model.
    Sets lowest-magnitude weights to zero without changing tensor dimensions.
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for pruning.")

    if pruning_ratio <= 0.0:
        stats = calculate_model_sparsity(model)
        stats["pruning_mode"] = "unstructured_magnitude"
        return stats

    pruning_ratio = min(max(pruning_ratio, 0.0), 0.95)

    parameters_to_prune = []
    for _, module in model.named_modules():
        if isinstance(module, nn.Linear):
            parameters_to_prune.append((module, "weight"))

    if parameters_to_prune:
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=pruning_ratio,
        )
        for module, param_name in parameters_to_prune:
            prune.remove(module, param_name)

    stats = calculate_model_sparsity(model)
    stats["pruning_mode"] = "unstructured_magnitude"
    return stats
