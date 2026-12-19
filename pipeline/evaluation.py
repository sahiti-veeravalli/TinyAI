"""
Model Evaluation, Calibration, Cost-Matrix Risk, and Statistical Analysis Module for TinyAI.

Implements Paper Section III (Eq. 1 & 2) and Section V (Table IV & Section V-E):
- Discrimination: ROC-AUC, PR-AUC, class prevalence
- Thresholded performance (threshold selected strictly on validation set):
  precision, recall, F1, specificity, balanced accuracy, MCC, recall@95% precision, L_risk
- Probability quality: Brier score, log-loss, Expected Calibration Error (ECE, 10 equal-width bins)
- Footprint & Runtime: serialized size (bytes & KB), parameter_count, nonzero_count, sparsity,
  mean/p50/p95/p99 latency, throughput QPS, peak resident memory
- Constrained Objective J(c) and feasibility verification
- Multi-seed aggregation (mean +/- std, 95% CI) and paired Wilcoxon signed-rank tests
  with Holm-Bonferroni multiple-comparison correction.
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    balanced_accuracy_score,
    confusion_matrix,
)


@dataclass
class EvaluationMetrics:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    recall_at_95_precision: float
    expected_calibration_error: float
    model_size_kb: float
    latency_mean_ms: float
    latency_p95_ms: float
    throughput_qps: float
    within_1_to_2_percent: bool
    accuracy_gap_pct: float
    badge_status: str
    # Extended Paper Table IV metrics
    prevalence: float = 0.0
    threshold_used: float = 0.5
    specificity: float = 0.0
    balanced_accuracy: float = 0.0
    mcc: float = 0.0
    brier_score: float = 0.0
    log_loss_val: float = 0.0
    l_risk: float = 0.0
    model_size_bytes: int = 0
    zip_size_bytes: int = 0
    zip_size_kb: float = 0.0
    parameter_count: int = 0
    nonzero_count: int = 0
    sparsity: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p99_ms: float = 0.0
    cold_start_ms: float = 0.0
    peak_memory_mb: float = 0.0
    memory_tool: str = "psutil_process_rss"
    ece_bins: int = 10
    fn_count: int = 0
    fp_count: int = 0
    tn_count: int = 0
    tp_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def calculate_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) with equal-width probability bins."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = max(len(y_true_arr), 1)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        if i < n_bins - 1:
            mask = (y_prob_arr >= bin_lower) & (y_prob_arr < bin_upper)
        else:
            mask = (y_prob_arr >= bin_lower) & (y_prob_arr <= bin_upper)
        bin_size = int(np.sum(mask))

        if bin_size > 0:
            bin_acc = float(np.mean(y_true_arr[mask]))
            bin_conf = float(np.mean(y_prob_arr[mask]))
            ece += (bin_size / total_samples) * abs(bin_acc - bin_conf)

    return float(round(ece, 4))


def calculate_recall_at_fixed_precision(
    y_true: np.ndarray, y_prob: np.ndarray, min_precision: float = 0.95
) -> float:
    """Computes max recall achieved while maintaining precision >= min_precision."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    valid_recalls = recalls[precisions >= min_precision]
    return float(round(np.max(valid_recalls) if len(valid_recalls) > 0 else 0.0, 4))


def compute_risk_loss(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    cost_fn: float = 1.0,
    cost_fp: float = 1.0,
) -> float:
    """
    Paper Eq. 2:
        L_risk = C_FN * (FN / N) + C_FP * (FP / N)
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob) >= threshold).astype(np.int64)
    n = max(len(y_arr), 1)
    fn = int(np.sum((y_arr == 1) & (y_pred == 0)))
    fp = int(np.sum((y_arr == 0) & (y_pred == 1)))
    return float(round((cost_fn * fn + cost_fp * fp) / n, 6))


def select_optimal_threshold(
    y_val: np.ndarray,
    y_prob_val: np.ndarray,
    cost_fn: float = 1.0,
    cost_fp: float = 1.0,
    criterion: str = "risk",
) -> float:
    """
    Selects decision threshold strictly on validation data (never test data).
    - criterion='risk': minimizes L_risk = C_FN * FN/N + C_FP * FP/N
    - criterion='f1': maximizes F1 score
    """
    y_val_arr = np.asarray(y_val, dtype=np.int64)
    p_val = np.asarray(y_prob_val, dtype=np.float64)
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 37), np.quantile(p_val, np.linspace(0.05, 0.95, 19))]))
    candidates = np.clip(candidates, 0.01, 0.99)

    best_thr = 0.5
    if criterion == "f1":
        best_score = -1.0
        for thr in candidates:
            y_pred = (p_val >= thr).astype(np.int64)
            score = float(f1_score(y_val_arr, y_pred, zero_division=0))
            if score > best_score:
                best_score = score
                best_thr = float(thr)
    else:
        best_risk = float("inf")
        best_f1 = -1.0
        for thr in candidates:
            risk = compute_risk_loss(y_val_arr, p_val, threshold=float(thr), cost_fn=cost_fn, cost_fp=cost_fp)
            y_pred = (p_val >= thr).astype(np.int64)
            f1 = float(f1_score(y_val_arr, y_pred, zero_division=0))
            if risk < best_risk - 1e-9 or (abs(risk - best_risk) <= 1e-9 and f1 > best_f1):
                best_risk = risk
                best_f1 = f1
                best_thr = float(thr)

    return round(best_thr, 4)


def compute_objective_j(
    l_task: float,
    l_risk: float,
    size_kb: float,
    t95_ms: float,
    alpha_w: float = 1.0,
    beta_w: float = 1.0,
    gamma_w: float = 0.25,
    delta_w: float = 0.25,
) -> float:
    """
    Paper Eq. 1 constrained objective value:
        J(c) = alpha * L_task(c) + beta * L_risk(c) + gamma * log(1 + B(c)) + delta * log(1 + t95(c))
    """
    val = (
        alpha_w * float(l_task)
        + beta_w * float(l_risk)
        + gamma_w * float(np.log1p(max(size_kb, 0.0)))
        + delta_w * float(np.log1p(max(t95_ms, 0.0)))
    )
    return float(round(val, 6))


def check_constraints(
    l_risk_candidate: float,
    l_risk_teacher: float,
    size_kb: float,
    peak_memory_mb: float,
    t95_ms: float,
    epsilon: float = 0.15,
    b_max_kb: float = 64.0,
    m_max_mb: float = 512.0,
    t_max_ms: float = 5.0,
) -> Tuple[bool, List[str]]:
    """
    Checks Paper Eq. 1 feasibility constraints without silently relaxing limits:
        L_risk(c) - L_risk(T) <= epsilon
        B(c) <= B_max
        M(c) <= M_max
        t95(c) <= t_max
    """
    violations: List[str] = []
    if (l_risk_candidate - l_risk_teacher) > epsilon:
        violations.append(
            f"Risk degradation {l_risk_candidate - l_risk_teacher:.4f} > epsilon={epsilon:.4f}"
        )
    if size_kb > b_max_kb:
        violations.append(f"Size {size_kb:.2f} KB > B_max={b_max_kb:.2f} KB")
    if peak_memory_mb > m_max_mb:
        violations.append(f"Peak RAM {peak_memory_mb:.2f} MB > M_max={m_max_mb:.2f} MB")
    if t95_ms > t_max_ms:
        violations.append(f"p95 latency {t95_ms:.4f} ms > t_max={t_max_ms:.4f} ms")
    return len(violations) == 0, violations


def evaluate_model_comprehensive(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    size_bytes: int,
    latency_stats: Dict[str, Any],
    baseline_roc_auc: Optional[float] = None,
    threshold: float = 0.5,
    model_name: str = "Compressed Model",
    cost_fn: float = 1.0,
    cost_fp: float = 1.0,
    parameter_count: int = 0,
    nonzero_count: int = 0,
    sparsity: float = 0.0,
    peak_memory_mb: Optional[float] = None,
    zip_size_bytes: int = 0,
) -> EvaluationMetrics:
    """Full comprehensive metric evaluation against Paper Table IV criteria."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (p_arr >= threshold).astype(np.int64)

    acc = float(accuracy_score(y_arr, y_pred))
    prec = float(precision_score(y_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_arr, y_pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_arr, y_pred)) if len(np.unique(y_arr)) > 1 else acc
    mcc = float(matthews_corrcoef(y_arr, y_pred)) if len(np.unique(y_arr)) > 1 and len(np.unique(y_pred)) > 1 else 0.0

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / max(tn + fp, 1))

    prevalence = float(np.mean(y_arr))
    roc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.0
    brier = float(brier_score_loss(y_arr, p_arr))
    ll = float(log_loss(y_arr, p_arr, labels=[0, 1]))
    l_risk = compute_risk_loss(y_arr, p_arr, threshold=threshold, cost_fn=cost_fn, cost_fp=cost_fp)

    recall_95 = calculate_recall_at_fixed_precision(y_arr, p_arr, min_precision=0.95)
    ece = calculate_ece(y_arr, p_arr, n_bins=10)

    size_kb = round(size_bytes / 1024.0, 2)
    lat_mean = float(latency_stats.get("mean_ms", 1.0))
    lat_p50 = float(latency_stats.get("p50_ms", lat_mean))
    lat_p95 = float(latency_stats.get("p95_ms", lat_mean * 1.2))
    lat_p99 = float(latency_stats.get("p99_ms", lat_p95))
    cold_start = float(latency_stats.get("cold_start_ms", 0.0))
    qps = float(latency_stats.get("throughput_qps", 1000.0))
    mem_mb = float(
        peak_memory_mb
        if peak_memory_mb is not None
        else (latency_stats.get("peak_rss_mb") or 0.0)
    )
    mem_tool = str(latency_stats.get("memory_tool", "psutil_process_rss"))

    if baseline_roc_auc is not None and baseline_roc_auc > 0:
        gap_pct = round(((baseline_roc_auc - roc) / baseline_roc_auc) * 100.0, 2)
        within_tolerance = gap_pct <= 2.0
    else:
        gap_pct = 0.0
        within_tolerance = True

    badge_status = "PASS" if within_tolerance else "FAIL"

    return EvaluationMetrics(
        model_name=model_name,
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        roc_auc=round(roc, 4),
        pr_auc=round(pr_auc, 4),
        recall_at_95_precision=recall_95,
        expected_calibration_error=ece,
        model_size_kb=size_kb,
        latency_mean_ms=round(lat_mean, 4),
        latency_p95_ms=round(lat_p95, 4),
        throughput_qps=round(qps, 1),
        within_1_to_2_percent=within_tolerance,
        accuracy_gap_pct=gap_pct,
        badge_status=badge_status,
        prevalence=round(prevalence, 4),
        threshold_used=round(float(threshold), 4),
        specificity=round(spec, 4),
        balanced_accuracy=round(bal_acc, 4),
        mcc=round(mcc, 4),
        brier_score=round(brier, 4),
        log_loss_val=round(ll, 4),
        l_risk=l_risk,
        model_size_bytes=int(size_bytes),
        zip_size_bytes=int(zip_size_bytes),
        zip_size_kb=round(zip_size_bytes / 1024.0, 2) if zip_size_bytes else 0.0,
        parameter_count=int(parameter_count),
        nonzero_count=int(nonzero_count),
        sparsity=round(float(sparsity), 4),
        latency_p50_ms=round(lat_p50, 4),
        latency_p99_ms=round(lat_p99, 4),
        cold_start_ms=round(cold_start, 3),
        peak_memory_mb=round(mem_mb, 2),
        memory_tool=mem_tool,
        ece_bins=10,
        fn_count=int(fn),
        fp_count=int(fp),
        tn_count=int(tn),
        tp_count=int(tp),
    )


def summarize_across_seeds(values: List[float]) -> Dict[str, float]:
    """Computes mean, std, 95% confidence interval half-width across independent seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr)) if n > 0 else 0.0
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_95 = t_crit * (std / np.sqrt(n))
    else:
        ci_95 = 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_95": round(ci_95, 4),
        "min": round(float(np.min(arr)), 4) if n > 0 else 0.0,
        "max": round(float(np.max(arr)), 4) if n > 0 else 0.0,
    }


def paired_wilcoxon_holm(
    method_a_values: Dict[str, List[float]],
    method_b_values: Dict[str, List[float]],
    higher_is_better: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Performs paired Wilcoxon signed-rank tests across paired seeds per comparison key
    and applies Holm-Bonferroni multiple-comparison correction (Paper Section V-E).
    """
    keys = list(method_a_values.keys())
    raw_results: Dict[str, Dict[str, Any]] = {}
    p_vals: List[Tuple[str, float]] = []

    for k in keys:
        a = np.asarray(method_a_values[k], dtype=np.float64)
        b = np.asarray(method_b_values[k], dtype=np.float64)
        diff = (a - b) if higher_is_better else (b - a)
        wins = int(np.sum(diff > 1e-6))
        ties = int(np.sum(np.abs(diff) <= 1e-6))
        losses = int(np.sum(diff < -1e-6))

        if len(a) >= 2 and np.any(np.abs(diff) > 1e-12):
            try:
                res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
                stat_val = float(res.statistic)
                p_val = float(res.pvalue)
            except Exception:
                stat_val = 0.0
                p_val = 1.0
        else:
            stat_val = 0.0
            p_val = 1.0

        # Effect size: matched-pairs rank-biserial or Cohen's d on paired diffs
        std_d = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        effect_d = float(np.mean(diff) / std_d) if std_d > 1e-12 else 0.0

        raw_results[k] = {
            "n_pairs": len(a),
            "statistic": round(stat_val, 4),
            "p_value": round(p_val, 6),
            "effect_size_paired_d": round(effect_d, 4),
            "mean_diff": round(float(np.mean(diff)), 4),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "note": "With n<6 exact two-sided Wilcoxon cannot reach p<0.05" if len(a) < 6 else "standard",
        }
        p_vals.append((k, p_val))

    # Holm-Bonferroni step-down adjustment
    m = len(p_vals)
    sorted_p = sorted(p_vals, key=lambda x: x[1])
    running_max = 0.0
    for rank, (k, p) in enumerate(sorted_p):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        raw_results[k]["p_value_holm"] = round(running_max, 6)
        raw_results[k]["significant_holm_0_05"] = running_max < 0.05

    return raw_results
