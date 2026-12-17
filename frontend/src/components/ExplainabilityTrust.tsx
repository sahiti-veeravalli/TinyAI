"use client";

import React, { useEffect, useState } from "react";
import { ShieldCheck, Scale, CheckCircle2, Layers } from "lucide-react";
import { explainModel, EXPERIMENT_UNAVAILABLE_MSG } from "@/lib/api";

export default function ExplainabilityTrust() {
  const [activeTab, setActiveTab] = useState<"shap" | "fairness">("shap");
  const [fraudExplain, setFraudExplain] = useState<any>(null);
  const [censusExplain, setCensusExplain] = useState<any>(null);

  useEffect(() => {
    explainModel("credit_card_fraud").then((d) => setFraudExplain(d));
    explainModel("census_income").then((d) => setCensusExplain(d));
  }, []);

  const teacherImps = fraudExplain?.teacher_importances || [];
  const studentImps = fraudExplain?.student_importances || [];
  const studentByFeat: Record<string, number> = {};
  studentImps.forEach((item: any) => {
    studentByFeat[item.feature] = item.importance;
  });

  const fairness = censusExplain?.fairness;

  return (
    <section id="trust" className="py-20 border-t border-border/80 bg-surface/20 relative">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="max-w-3xl mb-12">
          <p className="text-xs font-mono uppercase text-lime tracking-wider mb-2">
            // 06 ATTRIBUTION &amp; FAIRNESS AUDITING_
          </p>
          <h2 className="font-display text-3xl sm:text-4xl font-extrabold text-text tracking-tight">
            Does Compression Alter Attribution or Fairness?
          </h2>
          <p className="text-muted mt-3 text-base sm:text-lg">
            Spearman rank correlation of feature importances and demographic parity comparisons loaded from backend evaluation endpoints (`/api/v1/explain`).
          </p>
        </div>

        <div className="flex items-center space-x-3 mb-8 border-b border-border/70 pb-3">
          <button
            onClick={() => setActiveTab("shap")}
            className={`flex items-center space-x-2 px-4 py-2 rounded-lg font-mono text-xs transition-colors ${
              activeTab === "shap"
                ? "bg-surface-2 border border-lime text-lime font-bold"
                : "text-muted hover:text-text"
            }`}
          >
            <Layers className="w-4 h-4 text-lime" />
            <span>Feature Attribution Preservation</span>
          </button>
          <button
            onClick={() => setActiveTab("fairness")}
            className={`flex items-center space-x-2 px-4 py-2 rounded-lg font-mono text-xs transition-colors ${
              activeTab === "fairness"
                ? "bg-surface-2 border border-lime text-lime font-bold"
                : "text-muted hover:text-text"
            }`}
          >
            <Scale className="w-4 h-4 text-violet" />
            <span>Fairness Audit (Census Income)</span>
          </button>
        </div>

        {activeTab === "shap" && (
          <div className="glass-card p-6 sm:p-8">
            {!fraudExplain ? (
              <div className="p-6 text-center font-mono text-xs text-muted">
                {EXPERIMENT_UNAVAILABLE_MSG}
              </div>
            ) : (
              <>
                <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-border/80 mb-6 gap-3">
                  <div>
                    <h3 className="font-display font-bold text-lg text-text">
                      Preservation Score: <span className="text-lime">{fraudExplain.preservation_score}</span>
                    </h3>
                    <p className="text-xs font-mono text-muted">
                      Status: {fraudExplain.preservation_status} (Spearman rank correlation)
                    </p>
                  </div>
                  <div className="badge-pass px-3 py-1 rounded-full font-mono text-xs font-bold flex items-center space-x-1.5 self-start">
                    <CheckCircle2 className="w-3.5 h-3.5 text-lime" />
                    <span>{fraudExplain.preservation_status}</span>
                  </div>
                </div>

                <div className="space-y-4 font-mono text-xs">
                  {teacherImps.slice(0, 6).map((feat: any, idx: number) => {
                    const sVal = studentByFeat[feat.feature] ?? 0;
                    return (
                      <div key={idx} className="space-y-1.5 p-3 rounded-lg bg-surface-2/60 border border-border/50">
                        <div className="flex justify-between items-center text-text font-bold">
                          <span>{feat.feature}</span>
                          <span className="text-muted text-[11px]">
                            Teacher: {feat.importance} | Student: {sVal}
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}

        {activeTab === "fairness" && (
          <div className="glass-card p-6 sm:p-8 space-y-6">
            {!fairness ? (
              <div className="p-6 text-center font-mono text-xs text-muted">
                {EXPERIMENT_UNAVAILABLE_MSG}
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6 font-mono text-xs">
                <div className="p-5 rounded-xl bg-surface-2 border border-border space-y-3">
                  <h4 className="font-bold text-sm text-text flex items-center space-x-2">
                    <Scale className="w-4 h-4 text-lime" />
                    <span>Demographic Parity Difference</span>
                  </h4>
                  <div className="space-y-1.5 pt-2">
                    <div className="flex justify-between p-2 rounded bg-surface border border-border">
                      <span className="text-muted">Teacher Model Gap:</span>
                      <span className="text-violet font-bold">{fairness.demographic_parity.teacher_gap}</span>
                    </div>
                    <div className="flex justify-between p-2 rounded bg-surface border border-border">
                      <span className="text-muted">TinyAI Student Gap:</span>
                      <span className="text-lime font-bold">{fairness.demographic_parity.student_gap}</span>
                    </div>
                    <div className="flex justify-between p-2 rounded bg-lime/10 border border-lime/30 text-lime font-bold">
                      <span>Delta:</span>
                      <span>{fairness.demographic_parity.delta}</span>
                    </div>
                  </div>
                </div>

                <div className="p-5 rounded-xl bg-surface-2 border border-border space-y-3">
                  <h4 className="font-bold text-sm text-text flex items-center space-x-2">
                    <ShieldCheck className="w-4 h-4 text-violet" />
                    <span>Equal Opportunity (TPR Parity)</span>
                  </h4>
                  <div className="space-y-1.5 pt-2">
                    <div className="flex justify-between p-2 rounded bg-surface border border-border">
                      <span className="text-muted">Teacher Model Gap:</span>
                      <span className="text-violet font-bold">{fairness.equal_opportunity.teacher_gap}</span>
                    </div>
                    <div className="flex justify-between p-2 rounded bg-surface border border-border">
                      <span className="text-muted">TinyAI Student Gap:</span>
                      <span className="text-lime font-bold">{fairness.equal_opportunity.student_gap}</span>
                    </div>
                    <div className="flex justify-between p-2 rounded bg-lime/10 border border-lime/30 text-lime font-bold">
                      <span>Delta:</span>
                      <span>{fairness.equal_opportunity.delta}</span>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
