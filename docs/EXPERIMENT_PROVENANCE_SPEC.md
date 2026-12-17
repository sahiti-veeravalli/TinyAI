# TinyAI Experiment Provenance & Reproducibility Specification

## 1. Immutable Experiment Identity
Every experimental run and session produces a deterministic or UUID-tagged immutable record:
- **Suite Run ID**: `suite_<timestamp>_<git_sha>` stored in `results/evidence/experiment_manifest.json`.
- **Interactive Session ID**: `res_<uuid>` stored in `results/research_sessions.json` and `results/experiments.json`.
- **Per-Run Key**: `(dataset_id, random_seed, method_or_candidate_id)` stored append-safe in `results/evidence/raw_metrics.jsonl` and `results/runs/<dataset_id>/seed_<seed>/`.

## 2. Recorded Provenance Fields
Each raw observation record stores:
- `experiment_id`, `dataset_id`, `dataset_source` (`real_csv` vs `synthetic_benchmark`), `dataset_sha256`
- `split_strategy`, `split_fingerprint`, `random_seed`
- `teacher_config` (model family, trees, depth, logit interface)
- `student_config` (initial/retained hidden dims, activation, epochs, optimizer, lr)
- `candidate_id`, `stage_order`, `pruning_ratio`, `distillation_temperature`, `distillation_lambda`, `quantization_mode`
- `constraints` (`cost_fn`, `cost_fp`, `epsilon`, `b_max_kb`, `m_max_mb`, `t_max_ms`)
- `validation_metrics` (used strictly for threshold & candidate selection)
- `test_metrics` (evaluated once post-selection)
- `model_size_bytes`, `parameter_count`, `nonzero_count`, `sparsity`
- `latency_ms` (`p50`, `p95`, `p99`, `mean`, `cold_start_ms`, `throughput_qps`)
- `peak_memory_mb` (fresh-process RSS via `psutil` + runtime overhead)
- `operator_report` (ONNX validity, INT8 ops, FP fallback ops, opset)
- `runtime_metadata` (Python, PyTorch, LightGBM, scikit-learn, ONNX Runtime versions)
- `hardware_metadata` (OS, CPU model/architecture, core count, single-thread protocol)
- `git_revision`, `started_at`, `completed_at`, `artifact_sha256`, `status` (`COMPLETED` | `FAILED` | `INFEASIBLE`)

## 3. Resumability & Non-Destructive Storage
- Completed `(dataset_id, seed)` checkpoints are written atomically to `results/runs/<dataset_id>/seed_<seed>/checkpoint.json`.
- When `--resume` is passed, completed `(dataset_id, seed)` pairs are loaded from verified checkpoints instead of overwriting prior runs.
- Failed runs are written explicitly with `status="FAILED"` and `error_message` and are never silently dropped.

## 4. Traceability Guarantee
All tables (`paper_tables.md`, `baseline_comparison.csv`, `ablation_results.csv`, `candidate_results.csv`) and figures (`paper_figures/*.png`) are generated exclusively by aggregating `raw_metrics.jsonl` and `scheduler_decisions.json` via `pipeline/evidence.py`. No metric is ever hardcoded or manually edited.
