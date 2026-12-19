"""
Reproducible Benchmark, Baseline (B0-B9, P), Ablation (A-G), and Evidence Bundle Generator for TinyAI.

Executes genuine multi-seed training, physical structured pruning, KL-divergence
distillation, QAT, and ONNX INT8 quantization across all benchmark datasets.
Outputs auditable evidence into `results/` and `results/evidence/`.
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
    TEN_SEEDS,
    run_full_experiment_suite,
)


def main():
    parser = argparse.ArgumentParser(description="TinyAI Reproducible Paper Benchmark Harness")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--n-seeds", type=int, default=10, choices=[5, 10], help="Use 5 or 10 paired seeds when --seeds is omitted")
    parser.add_argument("--n-samples", type=int, default=2500)
    parser.add_argument("--b-max-kb", type=float, default=12.0)
    parser.add_argument("--stage-epochs", type=int, default=8)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--n-warmup", type=int, default=50)
    parser.add_argument("--n-iterations", type=int, default=500)
    parser.add_argument("--full-grid", action="store_true", help="Use full 18-candidate grid instead of 12-candidate grid")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing per-seed checkpoints")
    parser.add_argument("--no-fresh-rss", action="store_true", help="Skip fresh subprocess RSS calls for faster runs")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional deterministic max rows cap for real CSV datasets")
    parser.add_argument("--results-dir", type=str, default=None, help="Optional output results directory")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds else (TEN_SEEDS if args.n_seeds == 10 else DEFAULT_SEEDS)
    results_dir = os.path.abspath(args.results_dir) if args.results_dir else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))

    # Avoid PyTorch multi-thread lock contention on compact tabular MLPs during training
    # (ONNX Runtime inference remains strictly pinned to intra_op_num_threads=1).
    try:
        import torch
        torch.set_num_threads(2)
    except Exception:
        pass

    print("=" * 72)
    print("TinyAI: Starting Reproducible Empirical Benchmark, Ablation & Evidence Suite")
    print(f"Datasets: {args.datasets}")
    print(f"Seeds ({len(seeds)}): {seeds}")
    print(f"Timing protocol: batch_size=1, threads=1, warmup={args.n_warmup}, iters={args.n_iterations}")
    print(f"Resume checkpoints: {not args.no_resume} | Fresh RSS: {not args.no_fresh_rss}")
    print("=" * 72)

    report = run_full_experiment_suite(
        results_dir=results_dir,
        datasets=args.datasets,
        seeds=seeds,
        n_samples=args.n_samples,
        b_max_kb=args.b_max_kb,
        stage_epochs=args.stage_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        n_warmup=args.n_warmup,
        n_iterations=args.n_iterations,
        compact_grid=not args.full_grid,
        resume=not args.no_resume,
        measure_fresh_rss=not args.no_fresh_rss,
        max_rows=args.max_rows,
    )

    print("\n[SUCCESS] Decision Rules Summary:")
    print("  H1 (Scheduler vs Fixed B5):", report["decision_rules"]["H1"])
    print("  H2 (Neural Student vs B7 GBDT):", report["decision_rules"]["H2"])
    print("[SUCCESS] Evidence Bundle:", report["evidence_bundle"]["bundle_zip"])
    print("=" * 72)


if __name__ == "__main__":
    main()
