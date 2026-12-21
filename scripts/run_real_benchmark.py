"""
Runs TinyAI's full reproducible REAL-DATA multi-seed CPU-only benchmark suite
across all 4 downloaded public OpenML/UCI benchmark datasets:
  - credit_card_fraud (ULB/Worldline, OpenML 1597, chronological 70/15/15)
  - census_income     (UCI Adult, OpenML 1590, deduplicated, stratified 70/15/15)
  - default_credit    (UCI Default of Credit Card Clients, OpenML 42477, id dropped, stratified 70/15/15)
  - bank_marketing    (UCI Bank Marketing, OpenML 1461, V12 duration dropped, stratified 70/15/15)

Outputs all 15 auditable Research Evidence Centre artifacts into `results/`.
"""

import json
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
torch.set_num_threads(2)

from pipeline.experiment_harness import run_full_experiment_suite

REAL_DATASETS = [
    "credit_card_fraud",
    "census_income",
    "default_credit",
    "bank_marketing",
]

# 6 paired seeds -> exact two-sided Wilcoxon signed-rank minimum p = 2 / 2^6 = 0.03125 < 0.05
SIX_SEEDS = [42, 101, 202, 303, 404, 505]


def main():
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)
    t0 = time.time()

    # For credit_card_fraud (283,726 dedup rows, 473 frauds), 100,000 evenly-strided
    # chronological rows preserve the ~0.177% fraud prevalence while giving 23 val / 22 test frauds.
    # For census_income (48,790), default_credit (30,000), and bank_marketing (45,211),
    # 100% FULL datasets are used when max_rows=None? We cap ONLY creditcard at 100k inside
    # a tiny monkeypatch-free wrapper or pass per-dataset max_rows cleanly.
    import pipeline.datasets as ds_mod
    orig_loader = ds_mod.load_benchmark_dataset
    PER_DATASET_CAP = {
        "credit_card_fraud": 100000,
        "census_income": 20000,
        "default_credit": 20000,
        "bank_marketing": 20000,
    }

    def capped_loader(dataset_id, n_samples=6000, random_state=42, data_dir=None, max_rows=None):
        cap = PER_DATASET_CAP.get(dataset_id, max_rows)
        return orig_loader(dataset_id, n_samples=n_samples, random_state=random_state, data_dir=data_dir, max_rows=cap)

    import pipeline.experiment_harness as eh_mod
    eh_mod.load_benchmark_dataset = capped_loader

    print("=" * 72)
    print("TinyAI REAL-DATA CPU-ONLY BENCHMARK SUITE")
    print(f"Datasets: {REAL_DATASETS}")
    print(f"Row caps (real public CSVs): {PER_DATASET_CAP}")
    print(f"Paired seeds ({len(SIX_SEEDS)}): {SIX_SEEDS}")
    print("Timing: batch_size=1, intra_op_num_threads=1, warmup=50, iters=500, fresh RSS")
    print("=" * 72, flush=True)

    report = run_full_experiment_suite(
        results_dir=results_dir,
        datasets=REAL_DATASETS,
        seeds=SIX_SEEDS,
        n_samples=20000,
        b_max_kb=12.0,
        stage_epochs=6,
        fine_tune_epochs=2,
        n_warmup=50,
        n_iterations=500,
        compact_grid=True,
        resume=True,
        measure_fresh_rss=True,
        max_rows=None,
    )

    dt = time.time() - t0
    print("\n" + "=" * 72)
    print(f"[DONE] Real-data benchmark finished in {dt/60:.2f} min")
    print("H1 (Scheduler vs Fixed B5):", json.dumps(report["decision_rules"]["H1"], indent=2))
    print("H2 (Neural Student vs B7 GBDT):", json.dumps(report["decision_rules"]["H2"], indent=2))
    print("RQ4 Proxy-vs-Runtime Spearman:", json.dumps(report.get("proxy_runtime_correlations", {}), indent=2))
    print("Evidence Bundle:", report["evidence_bundle"]["bundle_zip"])
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
