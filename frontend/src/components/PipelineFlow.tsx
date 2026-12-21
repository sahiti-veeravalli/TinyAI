"use client";

import React, { useState } from "react";
import { Database, BrainCircuit, Scissors, Sparkles, Cpu, Sliders } from "lucide-react";

interface StageInfo {
  id: string;
  name: string;
  short: string;
  color: string;
  icon: any;
  whatItDoes: string;
  mathFormula: string;
  parameters: Record<string, string>;
  beforeMetric: string;
  afterMetric: string;
  paperRole: string;
}

const STAGES: StageInfo[] = [
  {
    id: "data",
    name: "01. Leakage-Free Splits & Profiling",
    short: "Data Splits",
    color: "var(--violet)",
    icon: Database,
    whatItDoes: "Constructs train/validation/test partitions and computes dataset descriptors strictly on training observations.",
    mathFormula: "IR = N_maj / N_min,   L_risk = (C_FN * FN + C_FP * FP) / N",
    parameters: {
      "Split Protocol": "70% Train / 15% Val / 15% Test",
      "Temporal & Entity Care": "Chronological / Grouped where required",
      "Leakage Guard": "Scalers & thresholds never touch test",
    },
    beforeMetric: "Raw enterprise tabular CSV with missingness and class skew",
    afterMetric: "Verified provenance, split SHA-256 fingerprint & descriptors",
    paperRole: "Establishes reproducible train-only statistics and explicit FN/FP error costs.",
  },
  {
    id: "teacher",
    name: "02. High-Capacity GBDT Teacher",
    short: "GBDT Teacher",
    color: "var(--violet)",
    icon: BrainCircuit,
    whatItDoes: "Trains a full LightGBM or XGBoost teacher on training data and maps binary probabilities to two-class logits.",
    mathFormula: "z_t = [0, ln(p_t / (1 - p_t))]   (probability-preserving logit map)",
    parameters: {
      "Model Family": "LightGBM / XGBoost (B0 Teacher)",
      "Size-Matched Control": "Truncated GBDT <= B_max (B7 baseline)",
      "Student Base": "Compact tabular MLP (32 -> 16 -> 1)",
    },
    beforeMetric: "Uncompressed ensemble outside tight edge budgets",
    afterMetric: "Calibrated probability-to-logit targets for compact MLP training",
    paperRole: "Provides tree-to-neural soft supervision alongside mandatory GBDT baselines.",
  },
  {
    id: "distill",
    name: "03. Eq. (3) Knowledge Distillation",
    short: "Distillation",
    color: "var(--violet)",
    icon: Sparkles,
    whatItDoes: "Minimizes convex combination of supervised cross-entropy and temperature-scaled KL divergence.",
    mathFormula: "L_KD = (1 - lambda) * L_CE(y, p_s) + lambda * T^2 * KL(p_t^T || p_s^T)",
    parameters: {
      "Temperature (T)": "Grid over validation settings (e.g., 2.0 - 4.0)",
      "Supervision Weight (λ)": "Declared grid (e.g., 0.5 - 0.75)",
      "Primary Loss": "Pure CE + T^2 KL (gamma = 0.0)",
    },
    beforeMetric: "B1 Student (supervised-only baseline without teacher guidance)",
    afterMetric: "Distilled student checkpoint carrying teacher probability structure",
    paperRole: "Transfers calibrated boundaries into compact dense layers prior to or after pruning.",
  },
  {
    id: "prune",
    name: "04. Physical Structured Pruning",
    short: "Structured Pruning",
    color: "var(--magenta)",
    icon: Scissors,
    whatItDoes: "Scores hidden units by importance, physically removes units, and rebuilds genuinely smaller dense matrices.",
    mathFormula: "H'_l = round((1 - rho) * H_l),   W'_l in R^{H'_{l-1} x H'_l}",
    parameters: {
      "Removal Unit": "Hidden neurons / channels (physical layer shrink)",
      "Pruning Ratio (ρ)": "Predeclared grid (e.g., 0.25 - 0.45)",
      "Post-Prune Budget": "Fixed fine-tuning recovery epochs",
    },
    beforeMetric: "Full student hidden widths (e.g., [32, 16])",
    afterMetric: "Reduced dense ONNX dimensions & lower parameter count",
    paperRole: "Avoids the zero-mask fallacy by measuring true smaller dense architectures.",
  },
  {
    id: "quantize",
    name: "05. STE QAT & INT8 Quantization",
    short: "INT8 Quantize",
    color: "var(--amber)",
    icon: Cpu,
    whatItDoes: "Enables straight-through fake quantization from the Quantize stage onward and exports verified ONNX INT8 models.",
    mathFormula: "q = clamp(round(w / s) + z, -128, 127)",
    parameters: {
      "Stage Ordering": "All 6 permutations of {KD, Prune, Quantize}",
      "INT8 Modes": "Dynamic QInt8 & Train-Calibrated Static QDQ",
      "Operator Audit": "Records INT8 ops vs FP fallback operators",
    },
    beforeMetric: "FP32 PyTorch student checkpoint",
    afterMetric: "Serialized ONNX artifact with verified inference & RSS",
    paperRole: "Enables fair empirical evaluation across all 6 stage permutations (RQ2).",
  },
  {
    id: "scheduler",
    name: "06. Validation-Driven Scheduler (P)",
    short: "Scheduler P",
    color: "var(--lime)",
    icon: Sliders,
    whatItDoes: "Scores every candidate on validation data, rejects constraint violators, and picks minimum J(c) deterministically.",
    mathFormula: "min_c J(c) = alpha*L_task + beta*L_risk + gamma*log(1+B) + delta*log(1+t95)",
    parameters: {
      "Hard Constraints": "delta_risk <= eps, B <= B_max, M <= M_max, t95 <= t_max",
      "Infeasibility Rule": "Reports INFEASIBLE explicitly (never relaxes bounds)",
      "Controls": "Compared against B5 (fixed) & B9 (random feasible)",
    },
    beforeMetric: "Predeclared finite candidate grid across all 6 orders",
    afterMetric: "Selected feasible ONNX package tested once on held-out split",
    paperRole: "Core research contribution testing constrained validation selection under asymmetric risk.",
  },
];

export default function PipelineFlow() {
  const [selectedStage, setSelectedStage] = useState<StageInfo>(STAGES[5]);

  return (
    <section id="pipeline" className="py-20 bg-surface/20 border-t border-border/80 relative">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="max-w-3xl mb-10">
          <span className="inline-block px-3 py-1 rounded-full bg-violet/15 border border-violet/35 text-[11px] font-mono uppercase text-violet tracking-wider mb-3">
            02 · Experimental Methodology
          </span>
          <h2 className="font-display text-3xl sm:text-4xl font-extrabold text-text tracking-tight">
            Reproducible Six-Stage Research Architecture
          </h2>
          <p className="text-muted mt-3 text-base sm:text-lg leading-relaxed">
            Every experiment separates tree teachers from compact neural students, executes all six stage permutations faithfully, and selects candidates strictly on validation evidence.
          </p>
        </div>

        {/* Selector Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 mb-8">
          {STAGES.map((stage, idx) => {
            const Icon = stage.icon;
            const isSelected = selectedStage.id === stage.id;
            return (
              <button
                key={stage.id}
                onClick={() => setSelectedStage(stage)}
                className={`p-4 rounded-2xl border text-left font-mono transition-all relative overflow-hidden flex flex-col justify-between h-28 ${
                  isSelected
                    ? "bg-surface-2 border-lime shadow-lime-glow"
                    : "bg-surface/80 border-border hover:border-violet/60"
                }`}
              >
                <div className="flex items-center justify-between w-full">
                  <div className="p-1.5 rounded-lg bg-surface border border-border" style={{ color: stage.color }}>
                    <Icon className="w-4 h-4" />
                  </div>
                  <span className="text-[11px] text-muted">0{idx + 1}</span>
                </div>
                <div>
                  <p className="text-xs font-bold text-text truncate">{stage.short}</p>
                  <p className="text-[10px] text-muted truncate">{stage.id.toUpperCase()}</p>
                </div>
                {isSelected && <div className="absolute bottom-0 left-0 right-0 h-0.5 bg-lime" />}
              </button>
            );
          })}
        </div>

        {/* Detail Card */}
        <div className="glass-card p-6 sm:p-8 relative">
          <div className="flex flex-wrap items-start justify-between gap-3 pb-4 border-b border-border mb-6">
            <div className="flex items-center space-x-3">
              <div className="p-2.5 rounded-xl border border-border bg-surface-2" style={{ color: selectedStage.color }}>
                <selectedStage.icon className="w-6 h-6" />
              </div>
              <div>
                <h3 className="font-display font-extrabold text-xl sm:text-2xl text-text">{selectedStage.name}</h3>
                <p className="text-xs font-mono text-muted mt-0.5">{selectedStage.whatItDoes}</p>
              </div>
            </div>
            <span
              className="px-3 py-1 rounded-full text-[11px] font-mono font-bold uppercase"
              style={{ backgroundColor: `${selectedStage.color}18`, color: selectedStage.color }}
            >
              Selected Stage
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
            <div className="lg:col-span-7 space-y-5">
              <div>
                <h4 className="text-xs font-mono uppercase tracking-wider text-muted mb-2">Mathematical Specification</h4>
                <div className="p-4 rounded-xl bg-surface-2 border border-border font-mono text-sm text-lime overflow-x-auto">
                  <code>{selectedStage.mathFormula}</code>
                </div>
              </div>

              <div>
                <h4 className="text-xs font-mono uppercase tracking-wider text-muted mb-2">Role in Paper Validation</h4>
                <div className="p-4 rounded-xl bg-violet/10 border border-violet/30 text-sm text-text leading-relaxed">
                  {selectedStage.paperRole}
                </div>
              </div>
            </div>

            <div className="lg:col-span-5 space-y-4">
              <h4 className="text-xs font-mono uppercase tracking-wider text-muted">Stage Parameters</h4>
              <div className="space-y-2 font-mono text-xs">
                {Object.entries(selectedStage.parameters).map(([key, val]) => (
                  <div key={key} className="flex items-center justify-between p-2.5 rounded-xl bg-surface-2/70 border border-border gap-2">
                    <span className="text-muted">{key}</span>
                    <span className="text-text font-semibold text-right">{val}</span>
                  </div>
                ))}
              </div>

              <div className="p-4 rounded-xl bg-surface-2/80 border border-border space-y-2.5 text-xs font-mono">
                <div>
                  <span className="text-muted block text-[10px] uppercase tracking-wider">Input State</span>
                  <span className="text-slate-300">{selectedStage.beforeMetric}</span>
                </div>
                <div>
                  <span className="text-muted block text-[10px] uppercase tracking-wider">Output State</span>
                  <span className="text-lime">{selectedStage.afterMetric}</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
