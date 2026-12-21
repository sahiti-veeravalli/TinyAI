"""
Creates a COMPLETE code + raw-data-provenance + config + stats reproducibility archive:
    results/TinyAI_Full_Reproducibility_Package.zip

Unlike TinyAI_Deployment_Proof_Bundle.zip (which verifies exported artifacts without retraining),
this archive lets independent reviewers reproduce the ENTIRE empirical study end-to-end:
  - Full Python pipeline source (`pipeline/*.py`)
  - Experiment, stats, proof-ZIP, and paper-build scripts (`scripts/*.py`)
  - Dataset preparation & SHA-256 verification metadata (`dataset_provenance.json`, `split_manifest.json`)
  - Exact raw per-seed metrics (`raw_runs.jsonl`, `paper_experiments.json`, `evidence/*.csv`, `evidence/*.json`)
  - Statistical analysis script (`verify_stats.py`) recomputing Table II/III & RQ4 from raw_runs.jsonl
  - Step-by-step `REPRODUCIBILITY.md`
"""

import hashlib
import os
import zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_ZIP = os.path.join(REPO, "results", "TinyAI_Full_Reproducibility_Package.zip")

REPRO_MD = """# TinyAI Full Reproducibility Package

This archive supplies the complete source code, configurations, dataset provenance, raw per-seed logs,
and statistical verification scripts required to independently reproduce the reported results in:
*TinyAI: Quantization, Pruning, and Distillation Pipeline for Enterprise Analytics Edge Devices*.

## 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```
See `results/evidence/experiment_manifest.json` for exact package versions and CPU/OS specs.

## 2. Dataset Retrieval & Anti-Leakage Preparation
All four datasets are public OpenML/UCI benchmarks (zero login required):
- `data/creditcard.csv`: https://openml.org/data/v1/download/1673544/creditcard.arff (OpenML 1597, ULB/Worldline)
- `data/adult.csv`: https://openml.org/data/v1/download/1595261/adult.arff (OpenML 1590, UCI Adult)
- `data/default_credit.csv`: https://openml.org/data/v1/download/21854402/default-of-credit-card-clients.arff (OpenML 42477, UCI Taiwan Credit)
- `data/bank.csv`: https://openml.org/data/v1/download/1586218/bank-marketing.arff (OpenML 1461, UCI Bank Marketing)

SHA-256 checksums and anti-leakage column drops (`V12` duration dropped from Bank; `id` dropped from Default Credit;
52 duplicates dropped from Adult) are recorded in `results/evidence/dataset_provenance.json`.

## 3. Recompute Statistics Directly from Raw Per-Seed Logs (No Retraining)
```bash
python scripts/verify_stats.py
```

## 4. Full End-to-End Benchmark Re-Execution
```bash
python scripts/run_real_benchmark.py
python scripts/build_proof_zip.py
python scripts/build_paper_and_pdf.py
```
Note: Running `run_real_benchmark.py` executes 4 real datasets x 6 paired seeds (`[42, 101, 202, 303, 404, 505]`),
supports per-seed checkpoint resumption, and generates all CSV/JSON/SHA-256 artifacts in `results/`.
"""

VERIFY_STATS = '''"""Recomputes Table II means, Table III Wilcoxon+Holm, and RQ4 Spearman correlations directly from results/raw_runs.jsonl."""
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
    print(f"\\n[{label}]")
    for (ds, w, t, l, md, p), ph in zip(rows, adj):
        print(f"  {ds:20s} W/T/L={w}/{t}/{l} dMean={md:+.4f} p={p:.4f} p_Holm={ph:.4f} sig={ph<0.05}")

# 2. RQ4 Spearman checks (all n=360, excl B6_* n=216, FP32 n=72, INT8 n=216)
onnx = [r for r in raw if r.get("metrics") and r.get("runtime")=="onnxruntime" and r["method"]!="B6"]
no_b6 = [r for r in onnx if not r["method"].startswith("B6_")]
fp32 = [r for r in onnx if r.get("quantization_mode")=="fp32" or r["method"] in ("B1","B2","B3")]
int8 = [r for r in onnx if r.get("quantization_mode") in ("dynamic","static") or r["method"] in ("B4","B5","P")]
print("\\n[RQ4 Spearman ZIP_KB vs p95_ms]")
for name, grp in [("All ONNX (excl B6 summary)", onnx), ("Excl B6_* perms", no_b6), ("FP32 students only", fp32), ("INT8 students only", int8)]:
    sr = stats.spearmanr([r["metrics"]["zip_size_kb"] for r in grp], [r["metrics"]["latency_p95_ms"] for r in grp])
    print(f"  {name:30s} n={len(grp):3d}  rho={sr.statistic:+.4f}  p={sr.pvalue:.6f}")
'''

def main():
    include_dirs = ["pipeline", "scripts", "tests"]
    include_files = [
        "requirements.txt",
        "pytest.ini",
        "results/paper_experiments.json",
        "results/raw_runs.jsonl",
        "results/table_v.md",
        "results/evidence/experiment_manifest.json",
        "results/evidence/dataset_provenance.json",
        "results/evidence/split_manifest.json",
        "results/evidence/statistical_analysis.json",
        "results/evidence/hardware_profile.json",
        "results/evidence/baseline_comparison.csv",
        "results/evidence/candidate_results.csv",
        "results/evidence/ablation_results.csv",
        "results/evidence/scheduler_decisions.json",
        "results/evidence/model_artifact_checksums.sha256",
        "results/evidence/reproducibility_report.md",
        "paper/TinyAI_Paper.tex",
        "paper/references.bib",
    ]
    # Write verify_stats.py into scripts/ so it is reusable directly in repo too
    vs_path = os.path.join(REPO, "scripts", "verify_stats.py")
    with open(vs_path, "w", encoding="utf-8") as f:
        f.write(VERIFY_STATS)

    if os.path.exists(OUT_ZIP):
        os.remove(OUT_ZIP)
    count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("REPRODUCIBILITY.md", REPRO_MD)
        count += 1
        for d in include_dirs:
            full_d = os.path.join(REPO, d)
            if not os.path.isdir(full_d):
                continue
            for root, _, files in os.walk(full_d):
                if "__pycache__" in root:
                    continue
                for fn in sorted(files):
                    if fn.endswith((".py", ".md", ".txt")):
                        fp = os.path.join(root, fn)
                        arc = os.path.relpath(fp, REPO).replace("\\", "/")
                        zf.write(fp, arcname=arc)
                        count += 1
        for rel in include_files:
            fp = os.path.join(REPO, rel)
            if os.path.exists(fp):
                zf.write(fp, arcname=rel)
                count += 1

    sha = hashlib.sha256(open(OUT_ZIP, "rb").read()).hexdigest()
    print(f"[OK] Built {OUT_ZIP} ({count} files, {os.path.getsize(OUT_ZIP)/1024:.1f} KB, SHA-256: {sha[:16]}...)")

if __name__ == "__main__":
    main()
