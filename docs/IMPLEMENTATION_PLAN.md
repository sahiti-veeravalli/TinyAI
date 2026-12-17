# TinyAI Implementation Plan

Phased execution plan aligned with Part 14 of the specification:

1. **Phase 1 — Research Audit & Documentation (Done)**
   - Create `docs/RESEARCH_COMPLIANCE_MATRIX.md`, `docs/EXISTING_IMPLEMENTATION_AUDIT.md`, `docs/IMPLEMENTATION_PLAN.md`, and `docs/EXPERIMENT_PROVENANCE_SPEC.md`.

2. **Phase 2 — Core ML & Metrics Verification**
   - Update `pipeline/evaluation.py`: add `fn_count`, `fp_count`, `tn_count`, `tp_count`, `hidden_dims` to `EvaluationMetrics`.
   - Update `pipeline/quantization.py`: ensure `measure_fresh_process_memory` uses lightweight fresh Python + ONNX Runtime + NumPy subprocess (not importing PyTorch/LightGBM) so peak RSS reflects actual inference footprint (~40–100 MB instead of parent training process RSS ~633 MB).
   - Update `pipeline/datasets.py`: export complete dataset provenance metadata (source, version, license, URL, duplicate count, missing count, target definition, class distribution, split indices & split SHA-256).

3. **Phase 3 & 4 — Scheduler, Resumable Multi-Seed Harness & All Ablations (A–G)**
   - Update `pipeline/experiment_harness.py`:
     - Measure true fresh-subprocess inference RSS for ONNX artifacts (`measure_fresh_rss=True`) and LightGBM fresh RSS.
     - Support `--resume` using per-`(dataset, seed)` checkpoints on disk so interrupted runs continue cleanly without overwriting prior results.
     - Record failed runs explicitly with `status="FAILED"` and `error_message` instead of dropping them.
     - Support 5-seed and 10-paired-seed runs.
     - Implement **Ablation D** (compression-strength sensitivity: pruning ratio, temperature, lambda, static vs dynamic INT8), **Ablation E** (runtime sensitivity: FP32 vs INT8 ONNX + operator fallback table), and **Ablation F** (scheduler ablation: removing dataset descriptors / risk cost terms / footprint terms).

4. **Phase 5 — Research Evidence Centre (`pipeline/evidence.py`)**
   - Generate all 15 required artifacts into `results/evidence/`:
     1. `experiment_manifest.json`
     2. `dataset_provenance.json`
     3. `split_manifest.json`
     4. `candidate_results.csv`
     5. `raw_metrics.jsonl`
     6. `scheduler_decisions.json`
     7. `baseline_comparison.csv`
     8. `ablation_results.csv`
     9. `statistical_analysis.json`
     10. `hardware_profile.json`
     11. `model_artifact_checksums.sha256`
     12. `reproducibility_report.md`
     13. `paper_tables.md` (plus `.tex` and `.csv` exports)
     14. `paper_figures/` (high-resolution PNG charts generated from raw observations via Pillow)
     15. `research_evidence_bundle.zip`

5. **Phase 6 & 7 — Backend APIs & Frontend Scientific Integrity**
   - Add `/api/v1/research/evidence/*` and `/api/v1/research/ablations` endpoints in `backend/research_api.py`, plus SHA-256 integrity support for Raspberry Pi hardware benchmark uploads.
   - Remove all fabricated fallbacks in `frontend/src/lib/api.ts` and `Math.random()` synthetic Pareto generators in `DomainScheduler.tsx`; display `EXPERIMENT UNAVAILABLE — NO VERIFIED RESULT` when backend data is absent.
   - Label illustrative landing-page visuals clearly as demonstrations, and integrate **Ablation & Statistical Analysis** and **Research Evidence Centre** directly into `/console`.

6. **Phase 8 & 9 — Full Execution, Testing & Final Audit**
   - Execute 10-seed reproducible experiment suite across all 4 benchmark datasets to produce complete statistical evidence, tables, figures, and bundle.
   - Expand `tests/` (including data-traceability checks ensuring no fabricated results) and run the complete test suite + `npm run build`.
   - Update `docs/RESEARCH_COMPLIANCE_MATRIX.md` with exact verified status and artifact paths.
