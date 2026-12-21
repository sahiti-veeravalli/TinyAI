"use client";

import React, { useEffect, useState } from "react";
import { Download, FileText, CheckCircle2, XCircle, Sparkles, BookOpen, FlaskConical } from "lucide-react";
import { fetchAblation } from "@/lib/api";

// ---- Types ----

interface AblationRow {
  method: string;
  size_kb: number;
  latency_ms: number;
  roc_auc: number;
  pr_auc: number;
  retention_pct: number;
  within_tolerance: boolean;
}

interface BenchmarkRow {
  method: string;
  isTeacher: boolean;
  isTinyAI: boolean;
  roc_auc: number;
  pr_auc: number;
  f1: number;
  raw_kb: number;
  zip_kb: number;
  p95_ms: number;
  rss_mb: number;
}

// ---- Paper Table II data (hardcoded from verified paper results) ----

const BENCHMARK_DATA: Record<string, BenchmarkRow[]> = {
  fraud: [
    { method: "B0 (LightGBM Teacher)", isTeacher: true,  isTinyAI: false, roc_auc: 0.9762, pr_auc: 0.8079, f1: 0.623, raw_kb: 13.74,  zip_kb: 6.48,   p95_ms: 0.5226, rss_mb: 141.6 },
    { method: "B1 (MLP Supervised)",   isTeacher: false, isTinyAI: false, roc_auc: 0.9743, pr_auc: 0.8773, f1: 0.734, raw_kb: 7.12,   zip_kb: 6.16,   p95_ms: 0.0155, rss_mb: 55.0  },
    { method: "B2 (MLP + KD FP32)",    isTeacher: false, isTinyAI: false, roc_auc: 0.9822, pr_auc: 0.8391, f1: 0.836, raw_kb: 7.12,   zip_kb: 6.20,   p95_ms: 0.0151, rss_mb: 55.1  },
    { method: "B3 (KD + Prune)",        isTeacher: false, isTinyAI: false, roc_auc: 0.9787, pr_auc: 0.8802, f1: 0.775, raw_kb: 4.56,   zip_kb: 3.79,   p95_ms: 0.0149, rss_mb: 55.0  },
    { method: "B4 (KD + INT8)",         isTeacher: false, isTinyAI: false, roc_auc: 0.9699, pr_auc: 0.8842, f1: 0.783, raw_kb: 6.70,   zip_kb: 2.95,   p95_ms: 0.0205, rss_mb: 55.3  },
    { method: "B5 (KD+Prune+INT8 Fixed)", isTeacher: false, isTinyAI: false, roc_auc: 0.9824, pr_auc: 0.8812, f1: 0.817, raw_kb: 5.92, zip_kb: 2.17, p95_ms: 0.0233, rss_mb: 55.3  },
    { method: "B7 (GBDT size-matched)", isTeacher: true,  isTinyAI: false, roc_auc: 0.9757, pr_auc: 0.8098, f1: 0.623, raw_kb: 10.35,  zip_kb: 5.00,   p95_ms: 0.0335, rss_mb: 141.7 },
    { method: "B8 (Linear Baseline)",   isTeacher: false, isTinyAI: false, roc_auc: 0.9723, pr_auc: 0.7065, f1: 0.377, raw_kb: 0.79,   zip_kb: 0.70,   p95_ms: 0.0149, rss_mb: 54.9  },
    { method: "B9 (Best Single-Stage)", isTeacher: false, isTinyAI: false, roc_auc: 0.9705, pr_auc: 0.8339, f1: 0.824, raw_kb: 6.48,   zip_kb: 2.33,   p95_ms: 0.0226, rss_mb: 55.4  },
    { method: "P — TinyAI RG-PACS",     isTeacher: false, isTinyAI: true,  roc_auc: 0.9829, pr_auc: 0.8934, f1: 0.763, raw_kb: 6.13,   zip_kb: 2.42,   p95_ms: 0.0221, rss_mb: 55.3  },
  ],
  adult: [
    { method: "B0 (LightGBM Teacher)", isTeacher: true,  isTinyAI: false, roc_auc: 0.9257, pr_auc: 0.8256, f1: 0.701, raw_kb: 496.89, zip_kb: 191.09, p95_ms: 0.5056, rss_mb: 143.3 },
    { method: "B1 (MLP Supervised)",   isTeacher: false, isTinyAI: false, roc_auc: 0.8980, pr_auc: 0.7570, f1: 0.638, raw_kb: 5.12,   zip_kb: 4.33,   p95_ms: 0.0163, rss_mb: 55.0  },
    { method: "B5 (KD+Prune+INT8 Fixed)", isTeacher: false, isTinyAI: false, roc_auc: 0.9005, pr_auc: 0.7602, f1: 0.637, raw_kb: 5.60, zip_kb: 1.84, p95_ms: 0.0176, rss_mb: 55.3  },
    { method: "B7 (GBDT size-matched)", isTeacher: true,  isTinyAI: false, roc_auc: 0.8955, pr_auc: 0.7235, f1: 0.636, raw_kb: 9.89,   zip_kb: 4.63,   p95_ms: 0.0271, rss_mb: 141.7 },
    { method: "B8 (Linear Baseline)",   isTeacher: false, isTinyAI: false, roc_auc: 0.8785, pr_auc: 0.7170, f1: 0.585, raw_kb: 0.63,   zip_kb: 0.58,   p95_ms: 0.0154, rss_mb: 54.9  },
    { method: "P — TinyAI RG-PACS",     isTeacher: false, isTinyAI: true,  roc_auc: 0.9004, pr_auc: 0.7596, f1: 0.649, raw_kb: 5.76,   zip_kb: 2.04,   p95_ms: 0.0226, rss_mb: 55.4  },
  ],
  default_credit: [
    { method: "B0 (LightGBM Teacher)", isTeacher: true,  isTinyAI: false, roc_auc: 0.7825, pr_auc: 0.5653, f1: 0.510, raw_kb: 258.90, zip_kb: 105.76, p95_ms: 0.3989, rss_mb: 142.3 },
    { method: "B5 (KD+Prune+INT8 Fixed)", isTeacher: false, isTinyAI: false, roc_auc: 0.7706, pr_auc: 0.5339, f1: 0.490, raw_kb: 5.78, zip_kb: 2.04, p95_ms: 0.0166, rss_mb: 55.4  },
    { method: "B7 (GBDT size-matched)", isTeacher: true,  isTinyAI: false, roc_auc: 0.7640, pr_auc: 0.5273, f1: 0.504, raw_kb: 10.70,  zip_kb: 5.18,   p95_ms: 0.0241, rss_mb: 141.9 },
    { method: "P — TinyAI RG-PACS",     isTeacher: false, isTinyAI: true,  roc_auc: 0.7723, pr_auc: 0.5389, f1: 0.494, raw_kb: 5.97,   zip_kb: 2.27,   p95_ms: 0.0175, rss_mb: 55.3  },
  ],
  bank_marketing: [
    { method: "B0 (LightGBM Teacher)", isTeacher: true,  isTinyAI: false, roc_auc: 0.7955, pr_auc: 0.4259, f1: 0.471, raw_kb: 358.43, zip_kb: 139.59, p95_ms: 0.3865, rss_mb: 142.6 },
    { method: "B5 (KD+Prune+INT8 Fixed)", isTeacher: false, isTinyAI: false, roc_auc: 0.7543, pr_auc: 0.3526, f1: 0.344, raw_kb: 5.62, zip_kb: 1.87, p95_ms: 0.0158, rss_mb: 55.3  },
    { method: "B7 (GBDT size-matched)", isTeacher: true,  isTinyAI: false, roc_auc: 0.7368, pr_auc: 0.3436, f1: 0.389, raw_kb: 9.85,   zip_kb: 4.65,   p95_ms: 0.0216, rss_mb: 141.7 },
    { method: "P — TinyAI RG-PACS",     isTeacher: false, isTinyAI: true,  roc_auc: 0.7555, pr_auc: 0.3613, f1: 0.371, raw_kb: 5.78,   zip_kb: 2.08,   p95_ms: 0.0174, rss_mb: 55.4  },
  ],
};

const DATASETS = [
  { id: "fraud",        label: "Credit Card Fraud" },
  { id: "adult",        label: "Census Income (Adult)" },
  { id: "default_credit", label: "Default Credit" },
  { id: "bank_marketing", label: "Bank Marketing" },
];

// ---- Sub-components ----

function BenchmarkTable({ dsId }: { dsId: string }) {
  const rows = BENCHMARK_DATA[dsId] ?? [];
  return (
    <div className="glass-card overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-left font-mono text-xs">
          <thead className="bg-surface-2/90 border-b border-border text-muted uppercase text-[10px]">
            <tr>
              <th className="py-3.5 px-4">Method</th>
              <th className="py-3.5 px-4">ROC-AUC</th>
              <th className="py-3.5 px-4">PR-AUC</th>
              <th className="py-3.5 px-4">F1</th>
              <th className="py-3.5 px-4">Raw KB</th>
              <th className="py-3.5 px-4">ZIP KB</th>
              <th className="py-3.5 px-4">p95 ms</th>
              <th className="py-3.5 px-4">RSS MB</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border/60">
            {rows.map((row, idx) => {
              const rowClass = row.isTinyAI
                ? "bg-lime/10 font-bold"
                : row.isTeacher
                ? "bg-violet/10"
                : "hover:bg-surface-2/40 transition-colors";
              return (
                <tr key={idx} className={rowClass}>
                  <td className="py-3.5 px-4 flex items-center space-x-2">
                    {row.isTinyAI && <Sparkles className="w-3.5 h-3.5 text-lime flex-shrink-0" />}
                    <span className={row.isTinyAI ? "text-lime" : row.isTeacher ? "text-violet" : "text-text"}>
                      {row.method}
                    </span>
                  </td>
                  <td className="py-3.5 px-4 text-text">{row.roc_auc.toFixed(4)}</td>
                  <td className="py-3.5 px-4 text-text">{row.pr_auc.toFixed(4)}</td>
                  <td className="py-3.5 px-4 text-text">{row.f1.toFixed(3)}</td>
                  <td className="py-3.5 px-4 text-text">{row.raw_kb.toFixed(2)}</td>
                  <td className="py-3.5 px-4 text-text">{row.zip_kb.toFixed(2)}</td>
                  <td className="py-3.5 px-4 text-violet">{row.p95_ms.toFixed(4)}</td>
                  <td className="py-3.5 px-4 text-text">{row.rss_mb.toFixed(1)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {/* Legend + note */}
      <div className="px-4 py-3 border-t border-border/60 flex flex-wrap gap-4 items-start text-[10px] font-mono text-muted">
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-3 h-3 rounded-sm bg-lime/30 border border-lime/50" />
          <span className="text-lime font-semibold">P — TinyAI RG-PACS (our method)</span>
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-3 h-3 rounded-sm bg-violet/30 border border-violet/50" />
          <span className="text-violet">B0 / B7 — GBDT teacher / size-matched control</span>
        </span>
        <span className="mt-1 w-full text-muted/80 leading-relaxed">
          Runtime disclosure: B0/B7 execute on native 1-thread LightGBM; all other entries execute on 1-thread ONNX Runtime CPUExecutionProvider. Thresholds minimize validation L&#x2080;&#x1D40F;&#x2096;.
        </span>
      </div>
      {/* Summary cards */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 px-4 pb-4 pt-2">
        {[
          { label: "Avg Size Reduction", value: "48.5×", sub: "P vs B0 raw" },
          { label: "Avg ZIP Reduction",  value: "52.5×", sub: "P vs B0 ZIP" },
          { label: "Avg Latency Reduct.", value: "22.8×", sub: "p95 CPU (ms)" },
          { label: "Avg RAM Reduction",  value: "2.6×",  sub: "Peak RSS" },
        ].map((card) => (
          <div key={card.label} className="bg-surface-2/60 border border-border rounded-lg px-3 py-2 text-center">
            <p className="text-[9px] font-mono uppercase text-muted tracking-wide">{card.label}</p>
            <p className="text-xl font-mono font-bold text-lime">{card.value}</p>
            <p className="text-[9px] text-muted">{card.sub}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

function AblationTab({
  selectedDs,
  onSelectDs,
  rows,
  loading,
}: {
  selectedDs: string;
  onSelectDs: (id: string) => void;
  rows: AblationRow[];
  loading: boolean;
}) {
  return (
    <>
      {/* Dataset selector */}
      <div className="flex flex-wrap items-center gap-2 mb-6 border-b border-border/60 pb-3">
        {DATASETS.map((ds) => (
          <button
            key={ds.id}
            onClick={() => onSelectDs(ds.id === "fraud" ? "credit_card_fraud" : ds.id === "adult" ? "census_income" : ds.id === "default_credit" ? "home_credit" : ds.id)}
            className={`px-4 py-2 rounded-lg font-mono text-xs transition-colors ${
              selectedDs === (ds.id === "fraud" ? "credit_card_fraud" : ds.id === "adult" ? "census_income" : ds.id === "default_credit" ? "home_credit" : ds.id)
                ? "bg-surface-2 border border-lime text-lime font-bold"
                : "text-muted hover:text-text hover:bg-surface-2/40"
            }`}
          >
            {ds.label}
          </button>
        ))}
      </div>

      <div className="glass-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead className="bg-surface-2/90 border-b border-border text-muted uppercase text-[10px]">
              <tr>
                <th className="py-3.5 px-4">Compression Method</th>
                <th className="py-3.5 px-4">Model Size</th>
                <th className="py-3.5 px-4">Edge Latency</th>
                <th className="py-3.5 px-4">ROC-AUC</th>
                <th className="py-3.5 px-4">PR-AUC</th>
                <th className="py-3.5 px-4">Retained %</th>
                <th className="py-3.5 px-4 text-right">Within 1-2% Gate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border/60">
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-6 px-4 text-center text-muted">
                    {loading
                      ? "Loading measured ablation results from backend..."
                      : "Backend results unavailable — open /console to run live experiments."}
                  </td>
                </tr>
              ) : (
                rows.map((row, idx) => {
                  const isOurs = row.method.includes("TinyAI");
                  return (
                    <tr
                      key={idx}
                      className={isOurs ? "bg-lime/10 font-bold" : "hover:bg-surface-2/40 transition-colors"}
                    >
                      <td className="py-3.5 px-4 flex items-center space-x-2">
                        {isOurs && <Sparkles className="w-3.5 h-3.5 text-lime" />}
                        <span className={isOurs ? "text-lime" : "text-text"}>{row.method}</span>
                      </td>
                      <td className="py-3.5 px-4 text-text">{row.size_kb} KB</td>
                      <td className="py-3.5 px-4 text-violet">{row.latency_ms} ms</td>
                      <td className="py-3.5 px-4 text-text">{row.roc_auc}</td>
                      <td className="py-3.5 px-4 text-text">{row.pr_auc}</td>
                      <td className="py-3.5 px-4 text-text">{row.retention_pct}%</td>
                      <td className="py-3.5 px-4 text-right">
                        <span
                          className={`inline-flex items-center space-x-1 px-2.5 py-0.5 rounded-full text-[10px] font-bold ${
                            row.within_tolerance ? "badge-pass" : "badge-fail"
                          }`}
                        >
                          {row.within_tolerance ? (
                            <>
                              <CheckCircle2 className="w-3 h-3 text-lime" />
                              <span>PASS</span>
                            </>
                          ) : (
                            <>
                              <XCircle className="w-3 h-3 text-magenta" />
                              <span>FAIL</span>
                            </>
                          )}
                        </span>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}

// ---- Main component ----

export default function ResultsBenchmarks() {
  const [activeTab, setActiveTab] = useState<"benchmark" | "ablation">("benchmark");
  const [benchmarkDs, setBenchmarkDs] = useState("fraud");
  const [ablationDs, setAblationDs] = useState("credit_card_fraud");
  const [ablationMap, setAblationMap] = useState<Record<string, AblationRow[]>>({});
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchAblation().then((data) => {
      if (data && typeof data === "object") setAblationMap(data);
      setLoading(false);
    });
  }, []);

  const ablationRows: AblationRow[] = ablationMap[ablationDs] ?? [];

  // ---- Export helpers ----

  const exportCSV = () => {
    if (activeTab === "benchmark") {
      const rows = BENCHMARK_DATA[benchmarkDs] ?? [];
      const headers = "Method,ROC_AUC,PR_AUC,F1,Raw_KB,ZIP_KB,p95_ms,RSS_MB\n";
      const body = rows
        .map((r) => `"${r.method}",${r.roc_auc},${r.pr_auc},${r.f1},${r.raw_kb},${r.zip_kb},${r.p95_ms},${r.rss_mb}`)
        .join("\n");
      const blob = new Blob([headers + body], { type: "text/csv" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `TinyAI_Benchmark_${benchmarkDs}.csv`;
      a.click();
    } else {
      const headers = "Method,Size_KB,Latency_ms,ROC_AUC,PR_AUC,Retention_pct,Pass_Gate\n";
      const body = ablationRows
        .map((r) => `"${r.method}",${r.size_kb},${r.latency_ms},${r.roc_auc},${r.pr_auc},${r.retention_pct},${r.within_tolerance}`)
        .join("\n");
      const blob = new Blob([headers + body], { type: "text/csv" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `TinyAI_Ablation_${ablationDs}.csv`;
      a.click();
    }
  };

  const exportLaTeX = () => {
    let latex = "";
    if (activeTab === "benchmark") {
      const rows = BENCHMARK_DATA[benchmarkDs] ?? [];
      latex =
        "\\begin{table}[h]\n\\centering\n\\begin{tabular}{lcccccccc}\n\\toprule\nMethod & ROC-AUC & PR-AUC & F1 & Raw KB & ZIP KB & p95 ms & RSS MB \\\\\n\\midrule\n";
      rows.forEach((r) => {
        latex += `${r.method} & ${r.roc_auc} & ${r.pr_auc} & ${r.f1} & ${r.raw_kb} & ${r.zip_kb} & ${r.p95_ms} & ${r.rss_mb} \\\\\n`;
      });
      latex += `\\bottomrule\n\\end{tabular}\n\\caption{Full benchmark results on ${benchmarkDs}}\\end{table}`;
    } else {
      latex =
        "\\begin{table}[h]\n\\centering\n\\begin{tabular}{lcccc}\n\\toprule\nMethod & Size (KB) & Latency (ms) & ROC-AUC & Retained (\\%) \\\\\n\\midrule\n";
      ablationRows.forEach((r) => {
        latex += `${r.method} & ${r.size_kb} & ${r.latency_ms} & ${r.roc_auc} & ${r.retention_pct}\\% \\\\\n`;
      });
      latex += `\\bottomrule\n\\end{tabular}\n\\caption{Ablation study on ${ablationDs}}\\end{table}`;
    }
    navigator.clipboard.writeText(latex);
    alert("LaTeX table copied to clipboard!");
  };

  return (
    <section id="benchmarks" className="py-20 border-t border-border/80 bg-surface/20 relative">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Section Header */}
        <div className="flex flex-col md:flex-row md:items-end justify-between mb-8 gap-4">
          <div>
            <p className="text-xs font-mono uppercase text-lime tracking-wider mb-2">
              // 04 EMPIRICAL BENCHMARKS &amp; ABLATIONS_
            </p>
            <h2 className="font-display text-3xl sm:text-4xl font-extrabold text-text tracking-tight">
              Results &amp; Benchmarks
            </h2>
            <p className="text-muted mt-2 text-sm sm:text-base max-w-2xl">
              Full Table II from the paper (6 paired seeds, 4 real datasets) and live ablation data from the backend harness.
            </p>
          </div>

          <div className="flex items-center space-x-2">
            <button
              onClick={exportCSV}
              className="px-3 py-1.5 rounded-lg bg-surface-2 border border-border hover:border-lime text-xs font-mono text-text flex items-center space-x-1.5 transition-colors"
            >
              <Download className="w-3.5 h-3.5 text-lime" />
              <span>Export CSV</span>
            </button>
            <button
              onClick={exportLaTeX}
              className="px-3 py-1.5 rounded-lg bg-surface-2 border border-border hover:border-violet text-xs font-mono text-text flex items-center space-x-1.5 transition-colors"
            >
              <FileText className="w-3.5 h-3.5 text-violet" />
              <span>Copy LaTeX</span>
            </button>
          </div>
        </div>

        {/* Top-level tabs */}
        <div className="flex items-center gap-1 mb-6 border-b border-border/60 pb-0">
          <button
            onClick={() => setActiveTab("benchmark")}
            className={`flex items-center gap-2 px-5 py-2.5 font-mono text-sm font-semibold border-b-2 transition-all -mb-px ${
              activeTab === "benchmark"
                ? "border-lime text-lime"
                : "border-transparent text-muted hover:text-text"
            }`}
          >
            <BookOpen className="w-4 h-4" />
            Full Benchmark (Table II)
          </button>
          <button
            onClick={() => setActiveTab("ablation")}
            className={`flex items-center gap-2 px-5 py-2.5 font-mono text-sm font-semibold border-b-2 transition-all -mb-px ${
              activeTab === "ablation"
                ? "border-violet text-violet"
                : "border-transparent text-muted hover:text-text"
            }`}
          >
            <FlaskConical className="w-4 h-4" />
            Ablation Study
          </button>
        </div>

        {/* Tab content */}
        {activeTab === "benchmark" ? (
          <>
            {/* Dataset selector for benchmark tab */}
            <div className="flex flex-wrap items-center gap-2 mb-6">
              {DATASETS.map((ds) => (
                <button
                  key={ds.id}
                  onClick={() => setBenchmarkDs(ds.id)}
                  className={`px-4 py-2 rounded-lg font-mono text-xs transition-colors ${
                    benchmarkDs === ds.id
                      ? "bg-surface-2 border border-lime text-lime font-bold"
                      : "text-muted hover:text-text hover:bg-surface-2/40"
                  }`}
                >
                  {ds.label}
                </button>
              ))}
            </div>
            <BenchmarkTable dsId={benchmarkDs} />
          </>
        ) : (
          <AblationTab
            selectedDs={ablationDs}
            onSelectDs={setAblationDs}
            rows={ablationRows}
            loading={loading}
          />
        )}
      </div>
    </section>
  );
}
