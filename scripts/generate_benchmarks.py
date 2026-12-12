"""
Reproducible Benchmark, Baseline (B0-B9, P), and Ablation Generator for TinyAI.

Executes genuine multi-seed training, physical structured pruning, KL-divergence
distillation, QAT, and ONNX INT8 quantization across all benchmark datasets.
Outputs fully auditable, measured results into:
- results/benchmarks.json
- results/ablation.json
- results/paper_experiments.json
- results/table_v.md
- results/raw_runs.jsonl
"""

import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline.experiment_harness import (
    DEFAULT_DATASETS,
    DEFAULT_SEEDS,
    run_full_experiment_suite,
)


def main():
    parser = argparse.ArgumentParser(description="TinyAI Reproducible Paper Benchmark Harness")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-samples", type=int, default=4000)
    parser.add_argument("--b-max-kb", type=float, default=12.0)
    parser.add_argument("--stage-epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=4)
    parser.add_argument("--n-warmup", type=int, default=50)
    parser.add_argument("--n-iterations", type=int, default=500)
    parser.add_argument("--full-grid", action="store_true", help="Use full 18-candidate grid instead of 12-candidate grid")
    args = parser.parse_args()

    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    print("=" * 72)
    print("TinyAI: Starting Reproducible Empirical Benchmark & Ablation Harness")
    print(f"Datasets: {args.datasets}")
    print(f"Seeds ({len(args.seeds)}): {args.seeds}")
    print(f"Timing protocol: batch_size=1, threads=1, warmup={args.n_warmup}, iters={args.n_iterations}")
    print("=" * 72)

    report = run_full_experiment_suite(
        results_dir=results_dir,
        datasets=args.datasets,
        seeds=args.seeds,
        n_samples=args.n_samples,
        b_max_kb=args.b_max_kb,
        stage_epochs=args.stage_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        n_warmup=args.n_warmup,
        n_iterations=args.n_iterations,
        compact_grid=not args.full_grid,
    )

    print("\n[SUCCESS] Decision Rules Summary:")
    print("  H1 (Scheduler vs Fixed B5):", report["decision_rules"]["H1"])
    print("  H2 (Neural Student vs B7 GBDT):", report["decision_rules"]["H2"])
    print(f"[SUCCESS] Results written to: {results_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()
