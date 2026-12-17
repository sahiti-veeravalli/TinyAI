"use client";

import React, { useState } from "react";
import Link from "next/link";
import { ArrowRight, Activity, Cpu, ShieldCheck, Sliders, Wrench } from "lucide-react";
import Navbar from "@/components/Navbar";
import Hero3D from "@/components/Hero3D";
import ProblemSection from "@/components/ProblemSection";
import PipelineFlow from "@/components/PipelineFlow";
import DomainScheduler from "@/components/DomainScheduler";
import Playground from "@/components/Playground";
import ResultsBenchmarks from "@/components/ResultsBenchmarks";
import EdgeSimulator from "@/components/EdgeSimulator";
import ExplainabilityTrust from "@/components/ExplainabilityTrust";
import DriftMonitor from "@/components/DriftMonitor";
import Footer from "@/components/Footer";
import AIAssistant from "@/components/AIAssistant";
import CommandPalette from "@/components/CommandPalette";

type LabTab = "scheduler" | "playground" | "edge" | "explainability" | "drift";

const LAB_TABS: { id: LabTab; label: string; desc: string; icon: any }[] = [
  { id: "scheduler", label: "Pareto Scheduler", desc: "Multi-objective validation trade-offs", icon: Sliders },
  { id: "playground", label: "Inference Studio", desc: "Teacher vs Student dual inference", icon: Wrench },
  { id: "edge", label: "Edge Budget", desc: "Illustrative target RAM/latency budget", icon: Cpu },
  { id: "explainability", label: "Attribution & Fairness", desc: "Spearman feature preservation", icon: ShieldCheck },
  { id: "drift", label: "Drift Monitor", desc: "Feature & prediction shift checks", icon: Activity },
];

export default function Home() {
  const [isCommandOpen, setIsCommandOpen] = useState(false);
  const [isAssistantOpen, setIsAssistantOpen] = useState(false);
  const [activeLab, setActiveLab] = useState<LabTab>("scheduler");

  return (
    <main className="min-h-screen bg-bg text-text relative selection:bg-magenta selection:text-white">
      <Navbar
        onOpenCommand={() => setIsCommandOpen(true)}
        onOpenAssistant={() => setIsAssistantOpen(true)}
      />

      {/* 1. Hero & Core Value */}
      <Hero3D />

      {/* 2. Research Problem & Scope */}
      <div id="problem">
        <ProblemSection />
      </div>

      {/* 3. End-to-End Methodology Pipeline */}
      <PipelineFlow />

      {/* 4. Empirical Benchmarks (All 4 Datasets) */}
      <ResultsBenchmarks />

      {/* 5. Consolidated Interactive Diagnostic Labs */}
      <section id="labs" className="py-20 border-t border-border/80 bg-surface/10">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-6">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
            <div>
              <p className="text-xs font-mono uppercase text-lime tracking-wider mb-2">
                // 05 SUPPLEMENTARY INTERACTIVE DIAGNOSTICS_
              </p>
              <h2 className="font-display text-3xl sm:text-4xl font-extrabold text-text tracking-tight">
                Interactive Component Labs
              </h2>
              <p className="text-muted mt-2 text-sm sm:text-base max-w-2xl">
                Switch tabs below to explore individual diagnostics, or open the full step-by-step Research Workbench to execute reproducible runs.
              </p>
            </div>
            <Link
              href="/console"
              className="btn-primary px-5 py-2.5 text-xs font-bold inline-flex items-center space-x-2 shrink-0"
            >
              <span>Open Full Research Workbench</span>
              <ArrowRight className="w-4 h-4 text-black" />
            </Link>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
            {LAB_TABS.map((tab) => {
              const Icon = tab.icon;
              const active = activeLab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveLab(tab.id)}
                  className={`p-3 rounded-xl border text-left transition-all ${
                    active
                      ? "bg-lime/15 border-lime text-text shadow-lime-glow"
                      : "bg-surface-2/70 border-border text-muted hover:text-text hover:border-border/90"
                  }`}
                >
                  <div className="flex items-center space-x-2 font-mono text-xs font-bold">
                    <Icon className={`w-4 h-4 ${active ? "text-lime" : "text-violet"}`} />
                    <span>{tab.label}</span>
                  </div>
                  <p className="text-[11px] text-muted mt-1 line-clamp-1">{tab.desc}</p>
                </button>
              );
            })}
          </div>

          <div className="rounded-2xl border border-border/80 bg-surface/40 overflow-hidden">
            {activeLab === "scheduler" && <DomainScheduler />}
            {activeLab === "playground" && <Playground />}
            {activeLab === "edge" && <EdgeSimulator />}
            {activeLab === "explainability" && <ExplainabilityTrust />}
            {activeLab === "drift" && <DriftMonitor />}
          </div>
        </div>
      </section>

      {/* 6. Footer & Citation */}
      <Footer />

      {/* Overlays */}
      <CommandPalette
        isOpen={isCommandOpen}
        onClose={() => setIsCommandOpen(false)}
        onOpenAssistant={() => setIsAssistantOpen(true)}
      />
      <AIAssistant
        isOpen={isAssistantOpen}
        onClose={() => setIsAssistantOpen(false)}
      />
    </main>
  );
}
