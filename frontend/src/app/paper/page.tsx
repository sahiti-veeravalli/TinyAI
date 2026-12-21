"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  CheckCircle2,
  XCircle,
  Copy,
  Check,
  Download,
  BookOpen,
  Database,
  BarChart2,
  ShieldCheck,
} from "lucide-react";
import Navbar from "@/components/Navbar";
import Footer from "@/components/Footer";

// ---- Constants ----

const PAPER_TITLE =
  "TinyAI: Quantization, Pruning, and Distillation Pipeline for Enterprise Analytics Edge Devices";

const AUTHORS = [
  { name: "Panakanti Pawan Kumar", role: "Assistant Professor (Corresponding Author)" },
  { name: "Veeravalli Sahiti",     role: "Student Researcher" },
  { name: "Bezawada Harika",       role: "Student Researcher" },
  { name: "Ginnela Sudiksha",      role: "Student Researcher" },
];

const ABSTRACT =
  "Enterprise tabular analytics—fraud detection, credit-default scoring, and marketing-response " +
  "ranking—must increasingly execute on commodity CPU endpoints under hard constraints on storage, " +
  "peak memory, and latency. This creates a gap: existing neural compression pipelines for vision " +
  "and speech cannot be applied to tabular gradient-boosted tree teachers without resolving the fixed " +
  "stage-ordering problem introduced by post-training quantization. This paper presents TinyAI with " +
  "RG-PACS (Risk-Gated, Permutation-Adaptive Compression Scheduling), which evaluates all 3! = 6 " +
  "permutations of knowledge distillation, structured pruning, and INT8 quantization under explicit " +
  "predictive-risk and resource constraints. Across four real public OpenML/UCI benchmarks (6 paired " +
  "seeds, zero synthetic data), TinyAI reduces full GBDT teachers by averages of 48.5× raw size, " +
  "52.5× ZIP size, 22.8× p95 CPU latency, and 2.6× peak RAM. The ZIP-size proxy finding " +
  "(Spearman ρ = 0.028, p = 0.6022) is a confirmed negative result: archive size cannot replace " +
  "runtime profiling for deployment decisions.";

const BIBTEX = `@article{pawankumar2025tinyai,
  title={TinyAI: Quantization, Pruning, and Distillation Pipeline for Enterprise Analytics Edge Devices},
  author={Panakanti Pawan Kumar and Veeravalli Sahiti and Bezawada Harika and Ginnela Sudiksha},
  institution={CMR Institute of Technology, Hyderabad, India},
  year={2025}
}`;

const KEY_RESULTS = [
  {
    value: "48.5×",
    label: "Avg Raw Size Reduction",
    sub: "vs GBDT teacher (B0), 4 datasets",
    color: "text-lime",
  },
  {
    value: "52.5×",
    label: "Avg ZIP Size Reduction",
    sub: "compressed archive vs B0 ZIP",
    color: "text-lime",
  },
  {
    value: "22.8×",
    label: "Avg p95 Latency Reduction",
    sub: "single-thread ONNX CPUExecutionProvider",
    color: "text-violet",
  },
  {
    value: "2.6×",
    label: "Avg Peak RAM Reduction",
    sub: "fresh-process RSS, batch size 1",
    color: "text-text",
  },
];

const DATASETS = [
  {
    name: "Credit Card Fraud (ULB)",
    source: "OpenML 1597",
    rows: "100,000",
    features: 30,
    positives: "0.18%",
    cfnCfp: "50:1",
    split: "chronological 70/15/15",
    sha: "990eca3c09",
  },
  {
    name: "Census Income (Adult)",
    source: "OpenML 1590",
    rows: "20,000",
    features: 14,
    positives: "23.94%",
    cfnCfp: "1:1",
    split: "stratified 70/15/15",
    sha: "f2dd569d37",
  },
  {
    name: "Default Credit (Taiwan)",
    source: "OpenML 42477",
    rows: "20,000",
    features: 23,
    positives: "22.12%",
    cfnCfp: "5:1",
    split: "stratified 70/15/15",
    sha: "49032480ef",
  },
  {
    name: "Bank Marketing (UCI)",
    source: "OpenML 1461",
    rows: "20,000",
    features: 15,
    positives: "11.70%",
    cfnCfp: "2:1",
    split: "stratified 70/15/15",
    sha: "af501c9fc5",
  },
];

const STAT_ITEMS = [
  {
    label: "H1 — Feasibility rule",
    detail: "P matches or exceeds B5 within 0.005 PR-AUC",
    result: "4/4 datasets",
    pass: true,
  },
  {
    label: "H2 — Pareto dominance rule",
    detail: "B7 does not Pareto-dominate P on PR-AUC × Raw KB",
    result: "4/4 datasets",
    pass: true,
  },
  {
    label: "Holm-corrected significance",
    detail: "0/12 comparisons reach α = 0.05 at n = 6 (floor p = 0.1250)",
    result: "0/12 significant",
    pass: false,
    note: "Needs n ≥ 8 seeds for p < 0.05 at this floor.",
  },
  {
    label: "RQ4 — ZIP size as latency proxy",
    detail: "Spearman ρ = 0.028, p = 0.6022, n = 360 ONNX evaluations",
    result: "No correlation (negative result)",
    pass: false,
    note: "ZIP size cannot replace runtime profiling.",
  },
];

// ---- Page ----

export default function PaperPage() {
  const [bibtexCopied, setBibtexCopied] = useState(false);

  const handleCopyBibtex = () => {
    navigator.clipboard.writeText(BIBTEX);
    setBibtexCopied(true);
    setTimeout(() => setBibtexCopied(false), 2500);
  };

  return (
    <div className="min-h-screen bg-bg text-text">
      <Navbar />

      <main className="pt-28 pb-24">
        <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 space-y-16">

          {/* ── Header ── */}
          <section className="space-y-6">
            <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-surface-2/90 border border-border">
              <BookOpen className="w-3.5 h-3.5 text-lime" />
              <span className="text-xs font-mono text-lime font-semibold tracking-wide">
                IEEE Research Paper — CMR Institute of Technology
              </span>
            </div>

            <h1 className="font-display text-3xl sm:text-4xl font-extrabold tracking-tight leading-tight text-text">
              {PAPER_TITLE}
            </h1>

            {/* Authors */}
            <div className="flex flex-wrap gap-4">
              {AUTHORS.map((a) => (
                <div key={a.name} className="glass-card px-4 py-2.5 text-sm">
                  <p className="font-semibold text-text">{a.name}</p>
                  <p className="text-xs text-muted font-mono">{a.role}</p>
                  <p className="text-xs text-muted">CMR Institute of Technology, Hyderabad</p>
                </div>
              ))}
            </div>

            {/* Abstract */}
            <div className="glass-card p-6 space-y-2">
              <p className="text-xs font-mono uppercase text-lime tracking-wider">Abstract</p>
              <p className="text-sm text-muted leading-relaxed">{ABSTRACT}</p>
            </div>
          </section>

          {/* ── Key Results ── */}
          <section className="space-y-5">
            <div>
              <p className="text-xs font-mono uppercase text-lime tracking-wider mb-1">
                // KEY RESULTS_
              </p>
              <h2 className="font-display text-2xl font-extrabold text-text">
                Measured compression gains
              </h2>
              <p className="text-sm text-muted mt-1">
                Averaged across 4 real datasets, 6 paired seeds each. P (TinyAI RG-PACS) vs B0 (GBDT teacher).
              </p>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              {KEY_RESULTS.map((r) => (
                <div
                  key={r.label}
                  className="glass-card p-5 flex flex-col items-center text-center space-y-1"
                >
                  <span className={`font-display text-4xl font-extrabold ${r.color}`}>
                    {r.value}
                  </span>
                  <span className="text-sm font-semibold text-text">{r.label}</span>
                  <span className="text-[11px] text-muted font-mono leading-tight">{r.sub}</span>
                </div>
              ))}
            </div>
          </section>

          {/* ── Statistical Validity ── */}
          <section className="space-y-5">
            <div>
              <p className="text-xs font-mono uppercase text-violet tracking-wider mb-1">
                // STATISTICAL VALIDITY_
              </p>
              <h2 className="font-display text-2xl font-extrabold text-text">
                Hypotheses and significance
              </h2>
            </div>
            <div className="space-y-3">
              {STAT_ITEMS.map((item) => (
                <div key={item.label} className="glass-card p-4 flex gap-4 items-start">
                  {item.pass ? (
                    <CheckCircle2 className="w-5 h-5 text-lime flex-shrink-0 mt-0.5" />
                  ) : (
                    <XCircle className="w-5 h-5 text-violet flex-shrink-0 mt-0.5" />
                  )}
                  <div className="space-y-0.5 flex-1">
                    <div className="flex flex-wrap items-center gap-3">
                      <span className="font-semibold text-text text-sm">{item.label}</span>
                      <span
                        className={`text-xs font-mono font-bold px-2 py-0.5 rounded-full ${
                          item.pass
                            ? "bg-lime/10 text-lime border border-lime/30"
                            : "bg-violet/10 text-violet border border-violet/30"
                        }`}
                      >
                        {item.result}
                      </span>
                    </div>
                    <p className="text-xs text-muted">{item.detail}</p>
                    {item.note && (
                      <p className="text-xs text-violet/80 font-mono mt-1">⚠ {item.note}</p>
                    )}
                  </div>
                </div>
              ))}
            </div>
            <div className="glass-card p-4 border-l-4 border-lime text-sm text-muted space-y-1">
              <p className="font-semibold text-text">Statistical power note</p>
              <p>
                At n = 6 paired seeds, the minimum achievable Holm-corrected p-value across 12
                comparisons is p_Holm = 0.1250 (exact floor: 4 × 2 / 2^6). The absence of significance
                reflects this mathematical ceiling, not the absence of an effect. Expanding to n ≥ 10
                seeds is required before claiming statistical significance on any single comparison.
              </p>
            </div>
          </section>

          {/* ── Dataset Provenance ── */}
          <section className="space-y-5">
            <div>
              <p className="text-xs font-mono uppercase text-lime tracking-wider mb-1">
                // DATASET PROVENANCE_
              </p>
              <h2 className="font-display text-2xl font-extrabold text-text">
                Four real OpenML / UCI datasets
              </h2>
              <p className="text-sm text-muted mt-1">
                All SHA-256 prefixes correspond to the row-capped CSVs used in the paper. Zero synthetic data.
              </p>
            </div>
            <div className="glass-card overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs">
                  <thead className="bg-surface-2/90 border-b border-border text-muted uppercase text-[10px]">
                    <tr>
                      <th className="py-3 px-4">Dataset</th>
                      <th className="py-3 px-4">Source</th>
                      <th className="py-3 px-4">Rows</th>
                      <th className="py-3 px-4">Feats</th>
                      <th className="py-3 px-4">Positives</th>
                      <th className="py-3 px-4">C_FN:C_FP</th>
                      <th className="py-3 px-4">Split</th>
                      <th className="py-3 px-4">SHA-256 (prefix)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border/60">
                    {DATASETS.map((ds) => (
                      <tr key={ds.name} className="hover:bg-surface-2/40 transition-colors">
                        <td className="py-3 px-4 text-text font-semibold">{ds.name}</td>
                        <td className="py-3 px-4 text-lime">{ds.source}</td>
                        <td className="py-3 px-4 text-text">{ds.rows}</td>
                        <td className="py-3 px-4 text-text">{ds.features}</td>
                        <td className="py-3 px-4 text-text">{ds.positives}</td>
                        <td className="py-3 px-4 text-violet">{ds.cfnCfp}</td>
                        <td className="py-3 px-4 text-muted">{ds.split}</td>
                        <td className="py-3 px-4">
                          <code className="text-lime bg-lime/10 px-1.5 py-0.5 rounded text-[10px]">
                            {ds.sha}
                          </code>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          {/* ── Download & Citation ── */}
          <section className="space-y-5">
            <div>
              <p className="text-xs font-mono uppercase text-lime tracking-wider mb-1">
                // RESOURCES_
              </p>
              <h2 className="font-display text-2xl font-extrabold text-text">
                Downloads &amp; citation
              </h2>
            </div>

            <div className="grid sm:grid-cols-2 gap-4">
              {/* Proof bundle download */}
              <div className="glass-card p-5 space-y-3">
                <div className="flex items-center gap-2">
                  <Download className="w-4 h-4 text-lime" />
                  <span className="font-semibold text-text">Deployment Proof Bundle</span>
                </div>
                <p className="text-xs text-muted">
                  Verified SHA-256 deployment proof ZIP (516.0 KB) containing the
                  ONNX models, benchmark logs, and provenance metadata.
                </p>
                <a
                  href="/api/v1/packages/TinyAI_Deployment_Proof_Bundle.zip"
                  className="btn-primary text-xs px-4 py-2 inline-flex items-center gap-2"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Download (516.0 KB)</span>
                </a>
              </div>

              {/* BibTeX */}
              <div className="glass-card p-5 space-y-3">
                <div className="flex items-center gap-2">
                  <BookOpen className="w-4 h-4 text-violet" />
                  <span className="font-semibold text-text">Cite This Paper</span>
                </div>
                <pre className="text-[10px] font-mono text-muted bg-surface-2/80 rounded p-3 overflow-x-auto leading-relaxed whitespace-pre-wrap">
                  {BIBTEX}
                </pre>
                <button
                  onClick={handleCopyBibtex}
                  className="flex items-center gap-2 px-4 py-2 rounded-lg bg-surface-2 border border-border hover:border-violet text-xs font-mono text-text transition-colors"
                >
                  {bibtexCopied ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-lime" />
                      <span className="text-lime">Copied!</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5 text-violet" />
                      <span>Copy BibTeX</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* API summary link */}
            <div className="glass-card p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <p className="font-semibold text-text text-sm">Machine-readable results</p>
                <p className="text-xs text-muted font-mono">GET /api/v1/paper/summary</p>
              </div>
              <a
                href="/api/v1/paper/summary"
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs font-mono text-lime hover:underline flex items-center gap-1"
              >
                <span>Open JSON →</span>
              </a>
            </div>

            {/* Launch console CTA */}
            <div className="glass-card p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-lime/20">
              <div>
                <p className="font-semibold text-text">Run the experiments yourself</p>
                <p className="text-xs text-muted mt-0.5">
                  The full pipeline is interactive in the Studio Console. Upload your own CSV or
                  select a benchmark dataset and reproduce all 6 stage orderings.
                </p>
              </div>
              <Link href="/console" className="btn-primary text-xs px-5 py-2.5 whitespace-nowrap">
                Launch Studio Console →
              </Link>
            </div>
          </section>

        </div>
      </main>

      <Footer />
    </div>
  );
}
