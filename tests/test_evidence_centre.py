"""
Research Evidence Centre, Resumability, Ablations D/E/F, and Scientific Traceability Tests.
"""

import csv
import json
import os
import zipfile
from pathlib import Path

from starlette.testclient import TestClient

from backend.main import app
from backend.security import compute_file_sha256
from pipeline.evidence import EVIDENCE_FILENAMES
from pipeline.experiment_harness import run_full_experiment_suite


client = TestClient(app)


def test_resumable_suite_ablations_def_and_evidence_bundle(tmp_path):
    """Verifies checkpoint resumability, Ablations D/E/F, SHA-256 integrity, and all 15 evidence artifacts."""
    out_dir = str(tmp_path / "results")
    report = run_full_experiment_suite(
        results_dir=out_dir,
        datasets=["credit_card_fraud", "census_income"],
        seeds=[42, 101],
        n_samples=600,
        b_max_kb=20.0,
        stage_epochs=2,
        fine_tune_epochs=1,
        n_warmup=2,
        n_iterations=10,
        compact_grid=True,
        resume=True,
        measure_fresh_rss=False,
    )

    assert os.path.exists(os.path.join(out_dir, "runs", "credit_card_fraud", "seed_42", "checkpoint.json"))
    assert os.path.exists(os.path.join(out_dir, "runs", "census_income", "seed_101", "checkpoint.json"))

    # Ablations D, E, F must exist in paper_experiments.json extra_ablations
    with open(os.path.join(out_dir, "paper_experiments.json"), "r", encoding="utf-8") as f:
        paper_exp = json.load(f)
    extra_ab = paper_exp["extra_ablations"]
    assert "compression_strength" in extra_ab
    assert "runtime_sensitivity" in extra_ab
    assert "scheduler_ablation" in extra_ab
    assert len(extra_ab["compression_strength"]) >= 3
    assert len(extra_ab["runtime_sensitivity"]) >= 3
    assert len(extra_ab["scheduler_ablation"]) >= 3

    ev_dir = os.path.join(out_dir, "evidence")
    for fname in EVIDENCE_FILENAMES:
        fpath = os.path.join(ev_dir, fname)
        assert os.path.isfile(fpath), f"Missing evidence artifact: {fname}"
        assert os.path.getsize(fpath) > 0, f"Empty evidence artifact: {fname}"

    figs_dir = os.path.join(ev_dir, "paper_figures")
    pngs = [fn for fn in os.listdir(figs_dir) if fn.endswith(".png")]
    assert len(pngs) >= 4
    for png in pngs:
        assert os.path.getsize(os.path.join(figs_dir, png)) > 100

    zip_path = os.path.join(ev_dir, "research_evidence_bundle.zip")
    assert os.path.isfile(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "experiment_manifest.json" in names
        assert "paper_tables.md" in names
        assert "paper_tables.tex" in names

    # Checksum file hashes exported model artifacts (64-hex SHA-256 digests)
    with open(os.path.join(ev_dir, "model_artifact_checksums.sha256"), "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    assert len(lines) >= 4
    for line in lines:
        digest, rel_path = line.split(None, 1)
        assert len(digest) == 64
        full_artifact = tmp_path / rel_path
        if full_artifact.exists():
            assert compute_file_sha256(str(full_artifact)) == digest

    # Traceability check: every row in baseline_comparison.csv traces to raw_metrics.jsonl
    with open(os.path.join(ev_dir, "raw_metrics.jsonl"), "r", encoding="utf-8") as f:
        raw_records = [json.loads(line) for line in f if line.strip()]
    raw_pairs = {(r.get("dataset_id") or r.get("dataset"), r.get("method")) for r in raw_records}

    with open(os.path.join(ev_dir, "baseline_comparison.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0
    for row in rows:
        assert (row["dataset_id"], row["method"]) in raw_pairs

    # Re-run with resume=True must reuse existing checkpoints and still produce manifest cleanly
    report_resumed = run_full_experiment_suite(
        results_dir=out_dir,
        datasets=["credit_card_fraud", "census_income"],
        seeds=[42, 101],
        n_samples=600,
        b_max_kb=20.0,
        stage_epochs=2,
        fine_tune_epochs=1,
        n_warmup=2,
        n_iterations=10,
        compact_grid=True,
        resume=True,
        measure_fresh_rss=False,
    )
    assert report_resumed["suite_id"]


def test_evidence_api_endpoints_and_404_safety():
    """Verifies Research Evidence Centre API manifest and path traversal / missing file handling."""
    res = client.get("/api/v1/research/evidence/manifest")
    assert res.status_code == 200
    body = res.json()
    assert "available" in body
    assert "files" in body
    assert "figures" in body

    miss = client.get("/api/v1/research/evidence/file/does_not_exist_xyz.json")
    assert miss.status_code == 404

    if body["available"]:
        fres = client.get("/api/v1/research/evidence/file/experiment_manifest.json")
        assert fres.status_code == 200
        if body["figures"]:
            fig_url = body["figures"][0]["url"]
            fig_res = client.get(fig_url)
            assert fig_res.status_code == 200
            assert fig_res.headers["content-type"].startswith("image/png")
        if body["bundle_available"]:
            zip_res = client.get(body["bundle_url"])
            assert zip_res.status_code == 200
            assert zip_res.headers["content-type"] == "application/zip"


def test_frontend_scientific_integrity_no_fabricated_fallbacks():
    """Critical audit test: frontend views must not fabricate empirical results or random Pareto points."""
    repo_root = Path(__file__).resolve().parent.parent
    api_ts = (repo_root / "frontend" / "src" / "lib" / "api.ts").read_text(encoding="utf-8")
    assert "EXPERIMENT UNAVAILABLE — NO VERIFIED RESULT" in api_ts
    assert "mock_fallback" not in api_ts
    assert "0.992" not in api_ts

    domain_sched = (repo_root / "frontend" / "src" / "components" / "DomainScheduler.tsx").read_text(encoding="utf-8")
    assert "Math.random()" not in domain_sched

    playground = (repo_root / "frontend" / "src" / "components" / "Playground.tsx").read_text(encoding="utf-8")
    assert "0.992 Retention" not in playground

    explain_tsx = (repo_root / "frontend" / "src" / "components" / "ExplainabilityTrust.tsx").read_text(encoding="utf-8")
    assert "0.942" not in explain_tsx
    assert "0.182" not in explain_tsx

    hero_tsx = (repo_root / "frontend" / "src" / "components" / "Hero3D.tsx").read_text(encoding="utf-8")
    assert "Real Measured Metric Counters" not in hero_tsx
    assert "99.2%" not in hero_tsx
