"""
Research Evidence Centre & Reproducibility Bundle Generator for TinyAI (Part 9).

Generates all 15 auditable outputs purely from measured experiment records:
1. experiment_manifest.json
2. dataset_provenance.json
3. split_manifest.json
4. candidate_results.csv
5. raw_metrics.jsonl
6. scheduler_decisions.json
7. baseline_comparison.csv
8. ablation_results.csv
9. statistical_analysis.json
10. hardware_profile.json
11. model_artifact_checksums.sha256
12. reproducibility_report.md
13. paper_tables.md (plus paper_tables.tex)
14. paper_figures/*.png
15. research_evidence_bundle.zip
"""

import csv
import json
import os
import subprocess
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from backend.security import compute_file_sha256


EVIDENCE_FILENAMES = [
    "experiment_manifest.json",
    "dataset_provenance.json",
    "split_manifest.json",
    "candidate_results.csv",
    "raw_metrics.jsonl",
    "scheduler_decisions.json",
    "baseline_comparison.csv",
    "ablation_results.csv",
    "statistical_analysis.json",
    "hardware_profile.json",
    "model_artifact_checksums.sha256",
    "reproducibility_report.md",
    "paper_tables.md",
    "paper_tables.tex",
]


def _get_git_revision(base_dir: str) -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=base_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unavailable"


def _get_package_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "torch", "onnx", "onnxruntime", "lightgbm", "xgboost", "skl2onnx", "psutil"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "unknown"))
        except Exception:
            versions[mod] = "not_installed"
    return versions


def _write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _draw_scatter_plot(
    out_path: str,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    points: List[Dict[str, Any]],
) -> None:
    """Renders a clean publication-style scatter chart to PNG using Pillow."""
    w, h = 920, 560
    pad_l, pad_r, pad_t, pad_b = 90, 40, 80, 90
    img = Image.new("RGB", (w, h), (15, 18, 26))
    draw = ImageDraw.Draw(img)

    # Title & metadata subtitle
    draw.text((pad_l, 18), title[:95], fill=(238, 242, 248))
    draw.text((pad_l, 40), subtitle[:115], fill=(155, 165, 185))

    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    x0, y0 = pad_l, pad_t + plot_h
    draw.rectangle([pad_l, pad_t, pad_l + plot_w, y0], outline=(60, 70, 90), width=1)

    valid_pts = [p for p in points if p.get("x") is not None and p.get("y") is not None]
    if not valid_pts:
        draw.text((pad_l + 40, pad_t + 80), "No measured points available.", fill=(240, 120, 150))
        img.save(out_path)
        return

    xs = [float(p["x"]) for p in valid_pts]
    ys = [float(p["y"]) for p in valid_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    x_span = max(xmax - xmin, 1e-6)
    y_span = max(ymax - ymin, 1e-6)
    xmin -= 0.08 * x_span
    xmax += 0.12 * x_span
    ymin = max(0.0, ymin - 0.10 * y_span)
    ymax += 0.12 * y_span
    x_span = max(xmax - xmin, 1e-6)
    y_span = max(ymax - ymin, 1e-6)

    # Grid & axis ticks
    for i in range(5):
        frac = i / 4.0
        gx = int(pad_l + frac * plot_w)
        gy = int(y0 - frac * plot_h)
        draw.line([(gx, pad_t), (gx, y0)], fill=(30, 36, 50), width=1)
        draw.line([(pad_l, gy), (pad_l + plot_w, gy)], fill=(30, 36, 50), width=1)
        xv = xmin + frac * x_span
        yv = ymin + frac * y_span
        draw.text((gx - 18, y0 + 8), f"{xv:.2f}", fill=(155, 165, 185))
        draw.text((16, gy - 6), f"{yv:.3f}", fill=(155, 165, 185))

    draw.text((pad_l + plot_w // 2 - 60, h - 32), x_label, fill=(210, 220, 235))
    draw.text((14, pad_t - 22), y_label, fill=(210, 220, 235))

    color_map = {
        "P": (198, 255, 61),
        "B0": (123, 92, 255),
        "B5": (255, 175, 55),
        "B7": (56, 189, 248),
        "B8": (168, 85, 247),
        "B9": (244, 114, 182),
        "feasible": (198, 255, 61),
        "infeasible": (255, 46, 147),
    }

    for idx, pt in enumerate(valid_pts):
        px = int(pad_l + ((float(pt["x"]) - xmin) / x_span) * plot_w)
        py = int(y0 - ((float(pt["y"]) - ymin) / y_span) * plot_h)
        col = color_map.get(str(pt.get("group", "")), (190, 200, 220))
        r = 6 if pt.get("highlight") else 4
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=(255, 255, 255))
        label = str(pt.get("label", ""))[:22]
        if label:
            offset_y = -14 if idx % 2 == 0 else 8
            draw.text((min(px + 8, w - 160), max(pad_t + 4, py + offset_y)), label, fill=col)

    img.save(out_path)


def _draw_bar_plot(
    out_path: str,
    title: str,
    subtitle: str,
    y_label: str,
    bars: List[Dict[str, Any]],
) -> None:
    """Renders a clean horizontal or vertical bar chart from measured data using Pillow."""
    w, h = 920, 560
    pad_l, pad_r, pad_t, pad_b = 240, 60, 80, 60
    img = Image.new("RGB", (w, h), (15, 18, 26))
    draw = ImageDraw.Draw(img)
    draw.text((24, 18), title[:95], fill=(238, 242, 248))
    draw.text((24, 40), subtitle[:115], fill=(155, 165, 185))

    if not bars:
        draw.text((40, 120), "No measured bars available.", fill=(240, 120, 150))
        img.save(out_path)
        return

    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max([float(b.get("value") or 0.0) for b in bars] + [1e-6]) * 1.15
    n = len(bars)
    row_h = max(18, min(42, plot_h // max(n, 1)))

    draw.text((pad_l, h - 28), y_label, fill=(210, 220, 235))
    for idx, b in enumerate(bars[:14]):
        val = float(b.get("value") or 0.0)
        y_top = pad_t + idx * row_h + 4
        bar_len = int((val / max_val) * plot_w)
        col = (198, 255, 61) if b.get("highlight") else ((255, 46, 147) if b.get("rejected") else (123, 92, 255))
        draw.text((20, y_top + 4), str(b.get("label", ""))[:30], fill=(220, 226, 235))
        draw.rectangle([pad_l, y_top, pad_l + max(bar_len, 2), y_top + row_h - 10], fill=col)
        draw.text((pad_l + bar_len + 8, y_top + 4), f"{val:.4f}", fill=(220, 226, 235))

    img.save(out_path)


def generate_evidence_bundle(
    results_dir: str,
    suite_id: str,
    datasets: List[str],
    seeds: List[int],
    all_seed_outputs: Dict[str, List[Dict[str, Any]]],
    raw_records: List[Dict[str, Any]],
    paper_report: Dict[str, Any],
    extra_ablations: Dict[str, Any],
    hardware_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generates all 15 required auditable research evidence artifacts in `results/evidence/`
    and bundles them into `results/evidence/research_evidence_bundle.zip`.
    """
    base_dir = os.path.abspath(os.path.join(results_dir, ".."))
    evidence_dir = os.path.join(results_dir, "evidence")
    figures_dir = os.path.join(evidence_dir, "paper_figures")
    os.makedirs(figures_dir, exist_ok=True)

    git_rev = _get_git_revision(base_dir)
    pkg_versions = _get_package_versions()
    generated_at = paper_report.get("generated_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    # 1. experiment_manifest.json
    manifest = {
        "suite_id": suite_id,
        "generated_at": generated_at,
        "git_revision": git_rev,
        "package_versions": pkg_versions,
        "datasets": datasets,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "constraints": paper_report.get("constraints", {}),
        "decision_rules": paper_report.get("decision_rules", {}),
        "total_raw_records": len(raw_records),
        "failed_runs": [
            {k: r.get(k) for k in ("dataset_id", "seed", "method", "status", "error_message")}
            for r in raw_records
            if r.get("status") == "FAILED"
        ],
    }
    with open(os.path.join(evidence_dir, "experiment_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 2. dataset_provenance.json & 3. split_manifest.json
    provenance_map: Dict[str, Any] = {}
    split_manifest: Dict[str, Any] = {}
    for ds in datasets:
        runs = all_seed_outputs.get(ds, [])
        if runs:
            provenance_map[ds] = runs[0].get("provenance", runs[0].get("data_metadata", {}))
            split_manifest[ds] = [
                {
                    "seed": r["seed"],
                    "split_strategy": (r.get("data_metadata") or {}).get("split_strategy"),
                    "split_fingerprint": (r.get("data_metadata") or {}).get("split_fingerprint"),
                    "split_indices_sha256": (r.get("data_metadata") or {}).get("split_indices_sha256"),
                    "split_counts": (r.get("provenance") or {}).get("split_counts"),
                    "leakage_free": (r.get("data_metadata") or {}).get("leakage_free"),
                }
                for r in runs
            ]
    with open(os.path.join(evidence_dir, "dataset_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(provenance_map, f, indent=2)
    with open(os.path.join(evidence_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2)

    # 4. candidate_results.csv & 6. scheduler_decisions.json
    candidate_rows: List[Dict[str, Any]] = []
    scheduler_decisions: Dict[str, List[Dict[str, Any]]] = {}
    for ds in datasets:
        scheduler_decisions[ds] = []
        for run in all_seed_outputs.get(ds, []):
            seed = run["seed"]
            sched = run.get("scheduler_grid_summary") or {}
            sel = sched.get("selected")
            rand_sel = sched.get("random_feasible")
            scheduler_decisions[ds].append({
                "seed": seed,
                "feasible": sched.get("feasible"),
                "n_feasible": sched.get("n_feasible"),
                "n_total": sched.get("n_total"),
                "infeasibility_reasons": sched.get("infeasibility_reasons", []),
                "dataset_descriptors": sched.get("dataset_descriptors", {}),
                "constraints": sched.get("constraints", {}),
                "selected_candidate_id": sel["config"]["candidate_id"] if sel else None,
                "selected_stage_order": sel["config"]["stage_order"] if sel else None,
                "selected_objective_j": sel.get("objective_j") if sel else None,
                "random_feasible_candidate_id": rand_sel["config"]["candidate_id"] if rand_sel else None,
                "random_feasible_objective_j": rand_sel.get("objective_j") if rand_sel else None,
            })
            for cand in sched.get("all_candidates", []):
                cfg = cand.get("config", {})
                op_rep = cand.get("operator_report", {})
                candidate_rows.append({
                    "suite_id": suite_id,
                    "dataset_id": ds,
                    "seed": seed,
                    "candidate_id": cfg.get("candidate_id"),
                    "stage_order": "->".join(cfg.get("stage_order", [])),
                    "pruning_ratio": cfg.get("pruning_ratio"),
                    "quantization_mode": cfg.get("quantization_mode"),
                    "distillation_temperature": cfg.get("distillation_temperature"),
                    "distillation_lambda": cfg.get("distillation_alpha"),
                    "val_roc_auc": cand.get("val_roc_auc"),
                    "val_pr_auc": cand.get("val_pr_auc"),
                    "val_log_loss": cand.get("val_log_loss"),
                    "val_l_risk": cand.get("val_l_risk"),
                    "val_threshold": cand.get("val_threshold"),
                    "size_bytes": cand.get("size_bytes"),
                    "size_kb": cand.get("size_kb"),
                    "peak_memory_mb": cand.get("peak_memory_mb"),
                    "t50_ms": cand.get("t50_ms"),
                    "t95_ms": cand.get("t95_ms"),
                    "parameter_count": cand.get("parameter_count"),
                    "nonzero_count": cand.get("nonzero_count"),
                    "retained_hidden_dims": json.dumps(cand.get("retained_hidden_dims", [])),
                    "int8_op_count": op_rep.get("int8_op_count"),
                    "fp_fallback_ops": json.dumps(op_rep.get("fp_fallback_ops", {})),
                    "objective_j": cand.get("objective_j"),
                    "feasible": cand.get("feasible"),
                    "selected_by_p": bool(sel and sel["config"]["candidate_id"] == cfg.get("candidate_id")),
                    "constraint_violations": "; ".join(cand.get("constraint_violations", [])),
                })

    _write_csv(
        os.path.join(evidence_dir, "candidate_results.csv"),
        [
            "suite_id", "dataset_id", "seed", "candidate_id", "stage_order", "pruning_ratio",
            "quantization_mode", "distillation_temperature", "distillation_lambda",
            "val_roc_auc", "val_pr_auc", "val_log_loss", "val_l_risk", "val_threshold",
            "size_bytes", "size_kb", "peak_memory_mb", "t50_ms", "t95_ms",
            "parameter_count", "nonzero_count", "retained_hidden_dims",
            "int8_op_count", "fp_fallback_ops", "objective_j", "feasible",
            "selected_by_p", "constraint_violations",
        ],
        candidate_rows,
    )
    with open(os.path.join(evidence_dir, "scheduler_decisions.json"), "w", encoding="utf-8") as f:
        json.dump(scheduler_decisions, f, indent=2)

    # 5. raw_metrics.jsonl
    with open(os.path.join(evidence_dir, "raw_metrics.jsonl"), "w", encoding="utf-8") as f:
        for r in raw_records:
            clean = {k: v for k, v in r.items() if k != "all_permutations"}
            clean["suite_id"] = suite_id
            f.write(json.dumps(clean) + "\n")

    # 7. baseline_comparison.csv
    baseline_rows: List[Dict[str, Any]] = []
    for ds, methods in paper_report.get("table_v", {}).items():
        for m, st in methods.items():
            if st.get("infeasible_all"):
                baseline_rows.append({
                    "suite_id": suite_id,
                    "dataset_id": ds,
                    "method": m,
                    "n_runs": st.get("n_runs", 0),
                    "n_feasible": 0,
                    "status": "INFEASIBLE",
                })
            else:
                baseline_rows.append({
                    "suite_id": suite_id,
                    "dataset_id": ds,
                    "method": m,
                    "n_runs": st.get("n_runs", 0),
                    "n_feasible": st.get("n_feasible", 0),
                    "roc_auc_mean": st["roc_auc"]["mean"],
                    "roc_auc_std": st["roc_auc"]["std"],
                    "roc_auc_ci95": st["roc_auc"]["ci_95"],
                    "pr_auc_mean": st["pr_auc"]["mean"],
                    "pr_auc_std": st["pr_auc"]["std"],
                    "pr_auc_ci95": st["pr_auc"]["ci_95"],
                    "f1_mean": st["f1"]["mean"],
                    "f1_std": st["f1"]["std"],
                    "brier_mean": st["brier_score"]["mean"],
                    "ece_mean": st["ece"]["mean"],
                    "l_risk_mean": st["l_risk"]["mean"],
                    "size_kb_mean": st["size_kb"]["mean"],
                    "p95_latency_ms_mean": st["p95_latency_ms"]["mean"],
                    "peak_memory_mb_mean": st["peak_memory_mb"]["mean"],
                    "status": "COMPLETED",
                })
    _write_csv(
        os.path.join(evidence_dir, "baseline_comparison.csv"),
        [
            "suite_id", "dataset_id", "method", "n_runs", "n_feasible",
            "roc_auc_mean", "roc_auc_std", "roc_auc_ci95",
            "pr_auc_mean", "pr_auc_std", "pr_auc_ci95",
            "f1_mean", "f1_std", "brier_mean", "ece_mean", "l_risk_mean",
            "size_kb_mean", "p95_latency_ms_mean", "peak_memory_mb_mean", "status",
        ],
        baseline_rows,
    )

    # 8. ablation_results.csv (A through G)
    ablation_rows: List[Dict[str, Any]] = []
    for ds, rows in paper_report.get("stage_order_ablation", {}).items():
        for row in rows:
            ablation_rows.append({
                "ablation_type": "A_stage_order",
                "dataset_id": ds,
                "variant": row["stage_order"],
                "n_runs": row["n_runs"],
                "n_feasible": row["n_feasible"],
                "roc_auc": row["roc_auc"]["mean"],
                "pr_auc": row["pr_auc"]["mean"],
                "l_risk": row["l_risk"]["mean"],
                "size_kb": row["size_kb"]["mean"],
                "p95_latency_ms": row["p95_latency_ms"]["mean"],
                "details": "",
            })
    for ds, sens in paper_report.get("sensitivities", {}).items():
        for item in sens.get("risk_sensitivity", []):
            ablation_rows.append({
                "ablation_type": "B_risk_sensitivity",
                "dataset_id": ds,
                "variant": f"CFN_CFP={item['cost_fn_ratio']}",
                "n_runs": 1,
                "n_feasible": item["n_feasible"],
                "details": json.dumps(item),
            })
        for item in sens.get("resource_sensitivity", []):
            ablation_rows.append({
                "ablation_type": "C_resource_sensitivity",
                "dataset_id": ds,
                "variant": f"Bmax={item['b_max_kb']}KB_tmax={item['t_max_ms']}ms",
                "n_runs": 1,
                "n_feasible": item["n_feasible"],
                "size_kb": item.get("selected_size_kb"),
                "details": json.dumps(item),
            })
    for item in extra_ablations.get("compression_strength", []):
        ablation_rows.append({
            "ablation_type": "D_compression_strength",
            "dataset_id": item["dataset_id"],
            "variant": item["variant"],
            "n_runs": 1,
            "n_feasible": 1 if item.get("feasible") else 0,
            "roc_auc": item.get("roc_auc"),
            "pr_auc": item.get("pr_auc"),
            "l_risk": item.get("l_risk"),
            "size_kb": item.get("size_kb"),
            "p95_latency_ms": item.get("p95_latency_ms"),
            "details": json.dumps(item),
        })
    for item in extra_ablations.get("runtime_sensitivity", []):
        ablation_rows.append({
            "ablation_type": "E_runtime_fp32_vs_int8",
            "dataset_id": item["dataset_id"],
            "variant": item["variant"],
            "n_runs": 1,
            "n_feasible": 1,
            "roc_auc": item.get("roc_auc"),
            "pr_auc": item.get("pr_auc"),
            "l_risk": item.get("l_risk"),
            "size_kb": item.get("size_kb"),
            "p95_latency_ms": item.get("p95_latency_ms"),
            "details": json.dumps(item),
        })
    for item in extra_ablations.get("scheduler_ablation", []):
        ablation_rows.append({
            "ablation_type": "F_scheduler_ablation",
            "dataset_id": item["dataset_id"],
            "variant": item["variant"],
            "n_runs": 1,
            "n_feasible": item.get("n_feasible", 0),
            "roc_auc": item.get("test_roc_auc"),
            "pr_auc": item.get("test_pr_auc"),
            "l_risk": item.get("test_l_risk"),
            "size_kb": item.get("size_kb"),
            "p95_latency_ms": item.get("p95_latency_ms"),
            "details": json.dumps(item),
        })

    _write_csv(
        os.path.join(evidence_dir, "ablation_results.csv"),
        [
            "ablation_type", "dataset_id", "variant", "n_runs", "n_feasible",
            "roc_auc", "pr_auc", "l_risk", "size_kb", "p95_latency_ms", "details",
        ],
        ablation_rows,
    )

    # 9. statistical_analysis.json
    with open(os.path.join(evidence_dir, "statistical_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "suite_id": suite_id,
                "n_seeds": len(seeds),
                "seeds": seeds,
                "wilcoxon_holm": paper_report.get("statistical_tests", {}),
                "decision_rules": paper_report.get("decision_rules", {}),
                "scheduler_ablation": extra_ablations.get("scheduler_ablation", []),
            },
            f,
            indent=2,
        )

    # 10. hardware_profile.json
    with open(os.path.join(evidence_dir, "hardware_profile.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "suite_id": suite_id,
                "desktop_cpu": hardware_metadata,
                "raspberry_pi": {
                    "status": "PENDING_PHYSICAL_HARDWARE",
                    "note": "No physical Raspberry Pi measurements were captured in this environment; desktop CPU values are never extrapolated to ARM.",
                },
            },
            f,
            indent=2,
        )

    # 11. model_artifact_checksums.sha256
    models_dir = os.path.join(results_dir, "models")
    checksum_lines: List[str] = []
    if os.path.isdir(models_dir):
        for fname in sorted(os.listdir(models_dir)):
            fpath = os.path.join(models_dir, fname)
            if os.path.isfile(fpath) and fname.endswith(".onnx"):
                checksum_lines.append(f"{compute_file_sha256(fpath)}  results/models/{fname}")
    with open(os.path.join(evidence_dir, "model_artifact_checksums.sha256"), "w", encoding="utf-8") as f:
        f.write("\n".join(checksum_lines) + ("\n" if checksum_lines else ""))

    # 13. paper_tables.md & paper_tables.tex
    _write_paper_tables(evidence_dir, suite_id, seeds, paper_report, extra_ablations)

    # 12. reproducibility_report.md
    _write_reproducibility_report(evidence_dir, manifest, provenance_map, hardware_metadata)

    # 14. paper_figures/*.png
    figure_paths = _generate_paper_figures(
        figures_dir=figures_dir,
        suite_id=suite_id,
        datasets=datasets,
        seeds=seeds,
        paper_report=paper_report,
        candidate_rows=candidate_rows,
        extra_ablations=extra_ablations,
    )

    # 15. research_evidence_bundle.zip
    zip_path = os.path.join(evidence_dir, "research_evidence_bundle.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in EVIDENCE_FILENAMES:
            fp = os.path.join(evidence_dir, fname)
            if os.path.exists(fp):
                zf.write(fp, fname)
        for fp in figure_paths:
            if os.path.exists(fp):
                zf.write(fp, os.path.join("paper_figures", os.path.basename(fp)))

    return {
        "evidence_dir": evidence_dir,
        "bundle_zip": zip_path,
        "figures": [os.path.basename(p) for p in figure_paths],
        "files": EVIDENCE_FILENAMES + ["research_evidence_bundle.zip"],
    }


def _write_paper_tables(
    evidence_dir: str,
    suite_id: str,
    seeds: List[int],
    paper_report: Dict[str, Any],
    extra_ablations: Dict[str, Any],
) -> None:
    md_lines = [
        "# TinyAI Paper Tables (Generated Automatically from Raw Runs)",
        "",
        f"Suite ID: `{suite_id}` | Seeds ({len(seeds)}): `{seeds}`",
        "",
        "## Table V — Baselines (B0–B9) and TinyAI Scheduler (P)",
        "",
        "| Dataset | Method | ROC-AUC | PR-AUC | F1 | Brier / ECE | Size (KB) | p95 Latency (ms) | Peak RAM (MB) | Feasible |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    tex_lines = [
        "% Auto-generated from measured runs: " + suite_id,
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Measured Multi-Seed Comparison Across Baselines (B0--B9) and TinyAI (P)}",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Dataset & Method & ROC-AUC & PR-AUC & F1 & Brier/ECE & Size (KB) & p95 (ms) & Feasible \\\\",
        "\\midrule",
    ]

    for ds, methods in paper_report.get("table_v", {}).items():
        for m, st in methods.items():
            if st.get("infeasible_all"):
                md_lines.append(f"| {ds} | {m} | INFEASIBLE | — | — | — | — | — | — | 0/{st['n_runs']} |")
                tex_lines.append(f"{ds.replace('_', ' ')} & {m.replace('_', '\\_')} & INFEASIBLE & -- & -- & -- & -- & -- & 0/{st['n_runs']} \\\\")
            else:
                md_lines.append(
                    f"| {ds} | {m} "
                    f"| {st['roc_auc']['mean']:.4f} ± {st['roc_auc']['std']:.4f} "
                    f"| {st['pr_auc']['mean']:.4f} ± {st['pr_auc']['std']:.4f} "
                    f"| {st['f1']['mean']:.4f} ± {st['f1']['std']:.4f} "
                    f"| {st['brier_score']['mean']:.4f} / {st['ece']['mean']:.4f} "
                    f"| {st['size_kb']['mean']:.2f} "
                    f"| {st['p95_latency_ms']['mean']:.4f} "
                    f"| {st['peak_memory_mb']['mean']:.1f} "
                    f"| {st['n_feasible']}/{st['n_runs']} |"
                )
                tex_lines.append(
                    f"{ds.replace('_', ' ')} & {m.replace('_', '\\_')} & "
                    f"{st['roc_auc']['mean']:.4f}$\\pm${st['roc_auc']['std']:.4f} & "
                    f"{st['pr_auc']['mean']:.4f}$\\pm${st['pr_auc']['std']:.4f} & "
                    f"{st['f1']['mean']:.4f} & {st['brier_score']['mean']:.4f}/{st['ece']['mean']:.4f} & "
                    f"{st['size_kb']['mean']:.2f} & {st['p95_latency_ms']['mean']:.4f} & "
                    f"{st['n_feasible']}/{st['n_runs']} \\\\"
                )

    tex_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]

    if extra_ablations.get("scheduler_ablation"):
        md_lines += ["", "## Scheduler Term Ablation (Ablation F)", "", "| Dataset | Variant | Feasible | Test ROC-AUC | Test PR-AUC | Test L_risk | Size (KB) |", "|---|---|---|---|---|---|---|"]
        for row in extra_ablations["scheduler_ablation"]:
            md_lines.append(
                f"| {row['dataset_id']} | {row['variant']} | {row['n_feasible']} | {row.get('test_roc_auc', '—')} | {row.get('test_pr_auc', '—')} | {row.get('test_l_risk', '—')} | {row.get('size_kb', '—')} |"
            )

    with open(os.path.join(evidence_dir, "paper_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    with open(os.path.join(evidence_dir, "paper_tables.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")


def _write_reproducibility_report(
    evidence_dir: str,
    manifest: Dict[str, Any],
    provenance_map: Dict[str, Any],
    hardware_metadata: Dict[str, Any],
) -> None:
    lines = [
        "# TinyAI Reproducibility Report",
        "",
        f"- **Suite ID**: `{manifest['suite_id']}`",
        f"- **Generated At**: `{manifest['generated_at']}`",
        f"- **Git Revision**: `{manifest['git_revision']}`",
        f"- **Seeds ({manifest['n_seeds']})**: `{manifest['seeds']}`",
        f"- **Platform**: `{hardware_metadata.get('platform')}`",
        f"- **CPU**: `{hardware_metadata.get('processor') or hardware_metadata.get('machine')}`",
        "",
        "## Dataset Provenance Summary",
    ]
    for ds, prov in provenance_map.items():
        lines.append(
            f"- **{ds}**: source=`{prov.get('data_source')}`, is_synthetic=`{prov.get('is_synthetic')}`, "
            f"rows=`{prov.get('row_count')}`, features=`{prov.get('feature_count')}`, split=`{prov.get('split_methodology')}`"
        )
    lines += [
        "",
        "## Package Versions",
        "```json",
        json.dumps(manifest["package_versions"], indent=2),
        "```",
        "",
        "## Reproduction Command",
        "```bash",
        "python scripts/generate_benchmarks.py --n-seeds 10 --n-samples 3000",
        "```",
    ]
    with open(os.path.join(evidence_dir, "reproducibility_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _generate_paper_figures(
    figures_dir: str,
    suite_id: str,
    datasets: List[str],
    seeds: List[int],
    paper_report: Dict[str, Any],
    candidate_rows: List[Dict[str, Any]],
    extra_ablations: Dict[str, Any],
) -> List[str]:
    paths: List[str] = []
    seed_sub = f"Suite={suite_id} | Seeds={seeds} | Metric=PR-AUC"

    for ds in datasets:
        methods = paper_report.get("table_v", {}).get(ds, {})
        # 1. PR-AUC vs Model Size
        pts_size = []
        pts_lat = []
        for m in ("B0", "B1", "B2", "B3", "B4", "B5", "B7", "B8", "B9", "P"):
            st = methods.get(m)
            if not st or st.get("infeasible_all"):
                continue
            pts_size.append({
                "x": st["size_kb"]["mean"],
                "y": st["pr_auc"]["mean"],
                "label": m,
                "group": m,
                "highlight": m in ("P", "B5", "B7"),
            })
            pts_lat.append({
                "x": st["p95_latency_ms"]["mean"],
                "y": st["pr_auc"]["mean"],
                "label": m,
                "group": m,
                "highlight": m in ("P", "B5", "B7"),
            })
        p1 = os.path.join(figures_dir, f"{ds}_prauc_vs_size.png")
        _draw_scatter_plot(p1, f"{ds}: PR-AUC vs Serialized Model Size", seed_sub, "Size (KB)", "PR-AUC", pts_size)
        paths.append(p1)

        p2 = os.path.join(figures_dir, f"{ds}_prauc_vs_p95_latency.png")
        _draw_scatter_plot(p2, f"{ds}: PR-AUC vs p95 Inference Latency", seed_sub, "p95 Latency (ms)", "PR-AUC", pts_lat)
        paths.append(p2)

        # 2. Candidate Feasibility & Pareto Points (from seed 0)
        ds_cands = [c for c in candidate_rows if c["dataset_id"] == ds and c["seed"] == seeds[0]]
        pts_cand = [
            {
                "x": c["size_kb"],
                "y": c["val_pr_auc"],
                "label": ("P*" if c["selected_by_p"] else ("OK" if c["feasible"] else "X")),
                "group": "feasible" if c["feasible"] else "infeasible",
                "highlight": bool(c["selected_by_p"]),
            }
            for c in ds_cands
        ]
        p3 = os.path.join(figures_dir, f"{ds}_candidate_pareto_feasibility.png")
        _draw_scatter_plot(p3, f"{ds}: Validation Pareto & Feasibility (Seed {seeds[0]})", seed_sub, "Size (KB)", "Val PR-AUC", pts_cand)
        paths.append(p3)

        # 3. Stage-order comparison bar chart
        so_rows = paper_report.get("stage_order_ablation", {}).get(ds, [])
        bars_so = [
            {"label": r["stage_order"].replace("distillation", "KD").replace("pruning", "Prune").replace("quantization", "INT8"), "value": r["pr_auc"]["mean"], "highlight": idx == 0}
            for idx, r in enumerate(sorted(so_rows, key=lambda x: x["pr_auc"]["mean"], reverse=True))
        ]
        p4 = os.path.join(figures_dir, f"{ds}_stage_order_comparison.png")
        _draw_bar_plot(p4, f"{ds}: Six Stage-Order Permutations", seed_sub, "Mean PR-AUC", bars_so)
        paths.append(p4)

    # 4. Overall comparisons: P vs B5, P vs B9, P vs B7 across datasets
    comp_bars = []
    for ds in datasets:
        ms = paper_report.get("table_v", {}).get(ds, {})
        for m in ("P", "B5", "B9", "B7"):
            if ms.get(m) and not ms[m].get("infeasible_all"):
                comp_bars.append({
                    "label": f"{ds[:10]}:{m}",
                    "value": ms[m]["pr_auc"]["mean"],
                    "highlight": m == "P",
                })
    p5 = os.path.join(figures_dir, "all_datasets_p_vs_b5_b9_b7.png")
    _draw_bar_plot(p5, "Scheduler (P) vs Fixed (B5), Random (B9), Size-Matched GBDT (B7)", seed_sub, "Mean PR-AUC", comp_bars)
    paths.append(p5)

    # 5. Sensitivity plots from extra_ablations
    comp_strength_bars = [
        {"label": f"{x['dataset_id'][:8]}:{x['variant']}", "value": x["pr_auc"], "highlight": "rho=0.2" in x["variant"]}
        for x in extra_ablations.get("compression_strength", [])
    ]
    if comp_strength_bars:
        p6 = os.path.join(figures_dir, "compression_strength_sensitivity.png")
        _draw_bar_plot(p6, "Ablation D: Compression-Strength Sensitivity", seed_sub, "Test PR-AUC", comp_strength_bars)
        paths.append(p6)

    sched_ab_bars = [
        {"label": f"{x['dataset_id'][:8]}:{x['variant']}", "value": x.get("test_pr_auc") or 0.0, "highlight": x["variant"] == "full_P"}
        for x in extra_ablations.get("scheduler_ablation", [])
    ]
    if sched_ab_bars:
        p7 = os.path.join(figures_dir, "scheduler_term_ablation.png")
        _draw_bar_plot(p7, "Ablation F: Scheduler Descriptor & Objective Term Ablation", seed_sub, "Test PR-AUC", sched_ab_bars)
        paths.append(p7)

    return paths
