"use client";

import React, { useEffect, useState } from "react";
import { Table, Download, FileText, CheckCircle2, XCircle, Filter, Sparkles } from "lucide-react";
import { fetchAblation } from "@/lib/api";

interface AblationRow {
  method: string;
  size_kb: number;
  latency_ms: number;
  roc_auc: number;
  pr_auc: number;
  retention_pct: number;
  within_tolerance: boolean;
}

export default function ResultsBenchmarks() {
  const [selectedDs, setSelectedDs] = useState("credit_card_fraud");
  const [ablationMap, setAblationMap] = useState<Record<string, AblationRow[]>>({});
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchAblation().then((data) => {
      if (data && typeof data === "object") {
        setAblationMap(data);
      }
      setLoading(false);
    });
  }, []);

  const rows: AblationRow[] = ablationMap[selectedDs] || [];

  const exportCSV = () => {
    const headers = "Method,Size_KB,Latency_ms,ROC_AUC,PR_AUC,Retention_pct,Pass_Gate\n";
    const body = rows
      .map((r) => `"${r.method}",${r.size_kb},${r.latency_ms},${r.roc_auc},${r.pr_auc},${r.retention_pct},${r.within_tolerance}`)
      .join("\n");
    const blob = new Blob([headers + body], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `TinyAI_Ablation_${selectedDs}.csv`;
    a.click();
  };

  const exportLaTeX = () => {
    let latex = "\\begin{table}[h]\n\\centering\n\\begin{tabular}{lcccc}\n\\toprule\nMethod & Size (KB) & Latency (ms) & ROC-AUC & Retained (\\%) \\\\\n\\midrule\n";
    rows.forEach((r) => {
      latex += `${r.method} & ${r.size_kb} & ${r.latency_ms} & ${r.roc_auc} & ${r.retention_pct}\\% \\\\\n`;
    });
    latex += "\\bottomrule\n\\end{tabular}\n\\caption{Ablation study on " + selectedDs + "}\\end{table}";
    navigator.clipboard.writeText(latex);
    alert("LaTeX table copied to clipboard!");
  };

  return (
    <section id="benchmarks" className="py-20 border-t border-border/80 bg-surface/20 relative">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Section Header */}
        <div className="flex flex-col md:flex-row md:items-end justify-between mb-10 gap-4">
          <div>
            <p className="text-xs font-mono uppercase text-lime tracking-wider mb-2">
              // 04 EMPIRICAL BENCHMARKS & ABLATIONS_
            </p>
            <h2 className="font-display text-3xl sm:text-4xl font-extrabold text-text tracking-tight">
              Ablation Study: Component Impact
            </h2>
            <p className="text-muted mt-2 text-sm sm:text-base max-w-2xl">
              Live measured ablation metrics loaded from the backend evaluation harness (`/api/v1/ablation`) across 10 independent paired random seeds (synthetic verification suite unless real CSVs are placed in `data/`).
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

        {/* Dataset Tabs */}
        <div className="flex flex-wrap items-center gap-2 mb-6 border-b border-border/60 pb-3">
          {[
            { id: "credit_card_fraud", label: "Credit Card Fraud" },
            { id: "census_income", label: "Census Income (Adult)" },
            { id: "home_credit", label: "Home Credit Default Risk" },
            { id: "bank_marketing", label: "Bank Marketing" },
          ].map((ds) => (
            <button
              key={ds.id}
              onClick={() => setSelectedDs(ds.id)}
              className={`px-4 py-2 rounded-lg font-mono text-xs transition-colors ${
                selectedDs === ds.id
                  ? "bg-surface-2 border border-lime text-lime font-bold"
                  : "text-muted hover:text-text hover:bg-surface-2/40"
              }`}
            >
              {ds.label}
            </button>
          ))}
        </div>

        {/* Table Container */}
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
                      {loading ? "Loading measured ablation results from backend..." : "Backend results unavailable — open /console to run live experiments."}
                    </td>
                  </tr>
                ) : rows.map((row, idx) => {
                  const isOurs = row.method.includes("TinyAI");
                  return (
                    <tr
                      key={idx}
                      className={
                        isOurs
                          ? "bg-lime/10 font-bold"
                          : "hover:bg-surface-2/40 transition-colors"
                      }
                    >
                      <td className="py-3.5 px-4 flex items-center space-x-2">
                        {isOurs && <Sparkles className="w-3.5 h-3.5 text-lime" />}
                        <span className={isOurs ? "text-lime" : "text-text"}>
                          {row.method}
                        </span>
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
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
