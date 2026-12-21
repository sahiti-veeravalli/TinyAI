"use client";

import React from "react";
import { Shield, Clock, HardDrive, Layers } from "lucide-react";

export default function ProblemSection() {
  const comparisons = [
    {
      title: "Serialized Footprint Budget",
      challenge: "Full GBDT ensembles and wider dense networks exceed strict serialized storage limits (B_max) on edge terminals.",
      protocol: "Exports physically pruned smaller student layers to ONNX and evaluates INT8 artifacts directly against B_max.",
      icon: HardDrive,
    },
    {
      title: "Tail Inference Latency (p95)",
      challenge: "Parameter count and zeroed weight sparsity alone do not guarantee faster dense matrix execution on target runtimes.",
      protocol: "Profiles actual single-thread batch=1 warm-up + 500-iteration median and p95 latency alongside isolated RSS.",
      icon: Clock,
    },
    {
      title: "Stage-Order Sensitivity",
      challenge: "Compression operators interact differently depending on sequence across fraud, credit risk, and census tabular data.",
      protocol: "Executes all six permutations of {KD, Structured Pruning, INT8 Quantization} using STE QAT rather than fixing one recipe.",
      icon: Layers,
    },
    {
      title: "Cost-Asymmetric Predictive Risk",
      challenge: "Global accuracy can mask severe false-negative degradation in rare-class fraud and credit underwriting tasks.",
      protocol: "Enforces validation risk bounds L_risk(c) - L_risk(T) <= eps with declared C_FN and C_FP costs before test evaluation.",
      icon: Shield,
    },
  ];

  return (
    <section id="overview" className="py-20 border-t border-border/80 bg-surface/30 relative">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="max-w-3xl mb-12">
          <span className="inline-block px-3 py-1 rounded-full bg-lime/10 border border-lime/30 text-[11px] font-mono uppercase text-lime tracking-wider mb-3">
            01 · Research Motivation
          </span>
          <h2 className="font-display text-3xl sm:text-4xl font-extrabold text-text tracking-tight">
            Why Fixed Compression Recipes Fail Tabular Edge Models
          </h2>
          <p className="text-muted mt-3 text-base sm:text-lg leading-relaxed">
            TinyAI treats stage ordering and compression strength as validation-driven experimental decisions bounded by application error costs and measured hardware limits.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {comparisons.map((item, idx) => {
            const Icon = item.icon;
            return (
              <div key={idx} className="glass-card p-6 space-y-4">
                <div className="flex items-center space-x-3">
                  <div className="p-2.5 rounded-xl bg-violet/10 border border-violet/30 text-lime">
                    <Icon className="w-5 h-5" />
                  </div>
                  <h3 className="font-display font-bold text-lg text-text">{item.title}</h3>
                </div>

                <div className="space-y-3 text-xs leading-relaxed">
                  <div className="p-3.5 rounded-xl bg-surface-2/80 border border-border">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-magenta font-semibold block mb-1">
                      Deployment Bottleneck
                    </span>
                    <span className="text-slate-300">{item.challenge}</span>
                  </div>

                  <div className="p-3.5 rounded-xl bg-lime/5 border border-lime/25">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-lime font-semibold block mb-1">
                      TinyAI Research Protocol
                    </span>
                    <span className="text-text">{item.protocol}</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
