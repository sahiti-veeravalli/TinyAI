"""Recomputes Table II means, Table III Wilcoxon+Holm, and RQ4 Spearman correlations directly from results/raw_runs.jsonl."""
import json, os, collections
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw_path = os.path.join(ROOT, "results", "raw_runs.jsonl")
raw = [json.loads(l) for l in open(raw_path, encoding="utf-8") if l.strip()]

datasets = ["credit_card_fraud", "census_income", "default_credit", "bank_marketing"]
print(f"Loaded {len(raw)} raw records.")

# 1. H1/H2 numerical check + exact Wilcoxon/Holm
def holm(pvals):
    m = len(pvals)
    idx = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run_max = 0.0
    for r, i in enumerate(idx):
        run_max = max(run_max, min(1.0, pvals[i] * (m - r)))
        adj[i] = run_max
    return adj

for label, other in [("P vs B5", "B5"), ("P vs B7", "B7"), ("P vs B9", "B9")]:
    ps, rows = [], []
    for ds in datasets:
        a = sorted([r for r in raw if r["dataset_id"]==ds and r["method"]=="P"], key=lambda r: r["seed"])
        b = sorted([r for r in raw if r["dataset_id"]==ds and r["method"]==other], key=lambda r: r["seed"])
        xa = np.array([r["metrics"]["pr_auc"] for r in a])
        xb = np.array([r["metrics"]["pr_auc"] for r in b])
        res = stats.wilcoxon(xa, xb, alternative="two-sided")
        ps.append(float(res.pvalue))
        rows.append((ds, int(np.sum(xa>xb)), int(np.sum(xa==xb)), int(np.sum(xa<xb)), float(np.mean(xa-xb)), float(res.pvalue)))
    adj = holm(ps)
    print(f"\n[{label}]")
    for (ds, w, t, l, md, p), ph in zip(rows, adj):
        print(f"  {ds:20s} W/T/L={w}/{t}/{l} dMean={md:+.4f} p={p:.4f} p_Holm={ph:.4f} sig={ph<0.05}")

# 2. RQ4 Spearman checks (all n=360, excl B6_* n=216, FP32 n=72, INT8 n=216)
onnx = [r for r in raw if r.get("metrics") and r.get("runtime")=="onnxruntime" and r["method"]!="B6"]
no_b6 = [r for r in onnx if not r["method"].startswith("B6_")]
fp32 = [r for r in onnx if r.get("quantization_mode")=="fp32" or r["method"] in ("B1","B2","B3")]
int8 = [r for r in onnx if r.get("quantization_mode") in ("dynamic","static") or r["method"] in ("B4","B5","P")]
print("\n[RQ4 Spearman ZIP_KB vs p95_ms]")
for name, grp in [("All ONNX (excl B6 summary)", onnx), ("Excl B6_* perms", no_b6), ("FP32 students only", fp32), ("INT8 students only", int8)]:
    sr = stats.spearmanr([r["metrics"]["zip_size_kb"] for r in grp], [r["metrics"]["latency_p95_ms"] for r in grp])
    print(f"  {name:30s} n={len(grp):3d}  rho={sr.statistic:+.4f}  p={sr.pvalue:.6f}")
