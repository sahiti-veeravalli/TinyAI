"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  BarChart3,
  Box,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Download,
  FileCode,
  HardDrive,
  History,
  Layers,
  Package,
  Play,
  RefreshCw,
  ShieldCheck,
  Sliders,
  UploadCloud,
  XCircle,
} from "lucide-react";
import {
  checkBackendHealth,
  clearApiBaseOverride,
  getApiBase,
  getRpiScriptDownloadUrl,
  hasPlaceholderEnvApiUrl,
  researchFetchEvidenceManifest,
  researchFetchHistory,
  researchFetchMultiseedResults,
  researchFetchSession,
  researchInitDataset,
  researchRunBaselines,
  researchRunBenchmark,
  researchRunCompression,
  researchRunScheduler,
  researchRunStageOrders,
  researchTrainModels,
  researchUploadRpiMeasurement,
  resolveApiUrl,
  setApiBaseOverride,
  uploadDataset,
} from "@/lib/api";

type SectionId =
  | "overview"
  | "dataset_training"
  | "compression_studio"
  | "pipeline_experiments"
  | "adaptive_scheduler"
  | "model_comparison"
  | "deployment_benchmarking"
  | "ablation_statistics"
  | "evidence_centre"
  | "experiment_history";

const SECTIONS: { id: SectionId; num: string; label: string; icon: any }[] = [
  { id: "overview", num: "01", label: "Overview", icon: Activity },
  { id: "dataset_training", num: "02", label: "Dataset & Training", icon: Database },
  { id: "compression_studio", num: "03", label: "Compression Studio", icon: Layers },
  { id: "pipeline_experiments", num: "04", label: "Pipeline Experiments", icon: RefreshCw },
  { id: "adaptive_scheduler", num: "05", label: "Adaptive Scheduler", icon: Sliders },
  { id: "model_comparison", num: "06", label: "Model Comparison", icon: BarChart3 },
  { id: "deployment_benchmarking", num: "07", label: "Deployment & Benchmarking", icon: Cpu },
  { id: "ablation_statistics", num: "08", label: "Ablations & Statistics", icon: ShieldCheck },
  { id: "evidence_centre", num: "09", label: "Research Evidence Centre", icon: Package },
  { id: "experiment_history", num: "10", label: "Experiment History", icon: History },
];

const BENCHMARK_DATASETS = [
  { id: "credit_card_fraud", name: "Credit Card Fraud", defaultCostFn: 50.0, desc: "30 features · ~1.5% fraud rate · chronological 70/15/15 split" },
  { id: "census_income", name: "Census Income (Adult)", defaultCostFn: 1.0, desc: "10 mixed features · stratified 70/15/15 split" },
  { id: "home_credit", name: "Home Credit Default Risk", defaultCostFn: 5.0, desc: "20 risk features · ~8% default rate · stratified 70/15/15 split" },
  { id: "bank_marketing", name: "Bank Marketing", defaultCostFn: 2.0, desc: "16 features · ~11.7% conversion · chronological 70/15/15 split" },
];

const ALL_SIX_PERMUTATIONS: string[][] = [
  ["distillation", "pruning", "quantization"],
  ["distillation", "quantization", "pruning"],
  ["pruning", "distillation", "quantization"],
  ["pruning", "quantization", "distillation"],
  ["quantization", "distillation", "pruning"],
  ["quantization", "pruning", "distillation"],
];

function fmt(val: any, digits: number = 4): string {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "Pending";
  return Number(val).toFixed(digits);
}

export default function ConsolePage() {
  const [activeSection, setActiveSection] = useState<SectionId>("overview");
  const [session, setSession] = useState<any>(null);
  const [historyList, setHistoryList] = useState<any[]>([]);
  const [multiseedData, setMultiseedData] = useState<any>(null);
  const [evidenceManifest, setEvidenceManifest] = useState<any>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [backendOk, setBackendOk] = useState<boolean>(true);
  const [backendDetail, setBackendDetail] = useState<string | null>(null);
  const [backendInput, setBackendInput] = useState<string>("");
  const [showBackendSetup, setShowBackendSetup] = useState<boolean>(false);

  // Module 1: Dataset & Training state
  const [sourceType, setSourceType] = useState<"benchmark" | "uploaded">("benchmark");
  const [selectedDatasetId, setSelectedDatasetId] = useState("credit_card_fraud");
  const [uploadedDatasetId, setUploadedDatasetId] = useState<string | null>(null);
  const [uploadedInspect, setUploadedInspect] = useState<any>(null);
  const [targetColumn, setTargetColumn] = useState<string>("");
  const [nSamples, setNSamples] = useState<number>(3000);
  const [randomSeed, setRandomSeed] = useState<number>(42);
  const [valSize, setValSize] = useState<number>(0.15);
  const [testSize, setTestSize] = useState<number>(0.15);
  const [costFn, setCostFn] = useState<number>(50.0);
  const [costFp, setCostFp] = useState<number>(1.0);

  const [teacherType, setTeacherType] = useState<"lightgbm" | "xgboost">("lightgbm");
  const [nEstimators, setNEstimators] = useState<number>(150);
  const [maxDepth, setMaxDepth] = useState<number>(6);
  const [temperature, setTemperature] = useState<number>(3.0);
  const [distillWeight, setDistillWeight] = useState<number>(0.65);
  const [studentEpochs, setStudentEpochs] = useState<number>(12);

  // Module 2: Compression Studio state
  const [studioOrder, setStudioOrder] = useState<string[]>(["distillation", "pruning", "quantization"]);
  const [pruningType, setPruningType] = useState<"structured_neurons" | "unstructured_magnitude">("structured_neurons");
  const [pruningRatio, setPruningRatio] = useState<number>(0.35);
  const [quantMode, setQuantMode] = useState<"dynamic" | "static" | "none">("dynamic");

  // Module 4: Risk-Aware Scheduler constraints
  const [bMaxKb, setBMaxKb] = useState<number>(12.0);
  const [tMaxMs, setTMaxMs] = useState<number>(5.0);
  const [mMaxMb, setMMaxMb] = useState<number>(512.0);
  const [epsilonRisk, setEpsilonRisk] = useState<number>(1.5);
  const [compactGrid, setCompactGrid] = useState<boolean>(true);

  // Module 6/7: Benchmark & RPi form
  const [benchArtifactKey, setBenchArtifactKey] = useState<"selected" | "compressed">("selected");
  const [sampleInputText, setSampleInputText] = useState<string>("");
  const [rpiForm, setRpiForm] = useState({
    device_model: "Raspberry Pi 4B",
    os_image: "Raspberry Pi OS 64-bit",
    cpu_governor: "performance",
    onnxruntime_version: "1.17.0",
    median_ms: "",
    p95_ms: "",
    peak_rss_mb: "",
    model_size_bytes: "",
  });

  const refreshHistory = async () => {
    const h = await researchFetchHistory();
    setHistoryList(h.sessions || []);
  };

  const refreshAllData = async () => {
    await refreshHistory();
    const ms = await researchFetchMultiseedResults();
    if (ms?.available) setMultiseedData(ms.data);
    const ev = await researchFetchEvidenceManifest();
    if (ev?.available) setEvidenceManifest(ev);
  };

  useEffect(() => {
    const initialBase = getApiBase();
    setBackendInput(initialBase);
    checkBackendHealth().then((hc) => {
      setBackendOk(hc.ok);
      setBackendDetail(hc.ok ? null : hc.detail || "Backend unreachable");
      if (!hc.ok || hasPlaceholderEnvApiUrl()) {
        setShowBackendSetup(true);
      }
      if (hc.ok) {
        refreshAllData();
      }
    });
  }, []);

  const handleSaveBackendUrl = async () => {
    setErrorMsg(null);
    try {
      const saved = setApiBaseOverride(backendInput);
      setBusyAction(`Checking backend health at ${saved}...`);
      const hc = await checkBackendHealth(saved);
      setBackendOk(hc.ok);
      if (hc.ok) {
        setBackendDetail(null);
        setShowBackendSetup(false);
        await refreshAllData();
      } else {
        setBackendDetail(hc.detail || `Saved URL (${saved}), but /health did not respond yet.`);
      }
    } catch (err: any) {
      setBackendOk(false);
      setBackendDetail(err?.message || "Invalid backend URL");
    } finally {
      setBusyAction(null);
    }
  };

  const handleResetBackendUrl = async () => {
    clearApiBaseOverride();
    const envOrDefault = getApiBase();
    setBackendInput(envOrDefault);
    const hc = await checkBackendHealth();
    setBackendOk(hc.ok);
    setBackendDetail(hc.ok ? null : hc.detail || null);
    if (hc.ok) await refreshAllData();
  };

  const handleUploadCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setErrorMsg(null);
    setBusyAction("Uploading and inspecting CSV...");
    try {
      const res = await uploadDataset(f);
      setUploadedDatasetId(res.dataset_id);
      setUploadedInspect(res);
      setTargetColumn(res.target_column || "");
      setSourceType("uploaded");
    } catch (err: any) {
      setErrorMsg(err.message || "Upload failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleInitDataset = async () => {
    setErrorMsg(null);
    setBusyAction("Preparing leakage-free train/val/test split...");
    try {
      const dsId = sourceType === "uploaded" && uploadedDatasetId ? uploadedDatasetId : selectedDatasetId;
      const doc = await researchInitDataset({
        dataset_id: dsId,
        source_type: sourceType,
        target_column: sourceType === "uploaded" && targetColumn ? targetColumn : undefined,
        n_samples: nSamples,
        random_seed: randomSeed,
        test_size: testSize,
        val_size: valSize,
        cost_fn: costFn,
        cost_fp: costFp,
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to initialize dataset");
    } finally {
      setBusyAction(null);
    }
  };

  const requireDatasetSession = (actionLabel: string): boolean => {
    if (!session?.session_id) {
      setErrorMsg(
        `Cannot run "${actionLabel}": Initialize a dataset & leakage-free split in Section 02 first (after confirming your backend URL connection above).`
      );
      return false;
    }
    return true;
  };

  const handleTrainModels = async () => {
    if (!requireDatasetSession("Train GBDT Teacher + Students")) return;
    setErrorMsg(null);
    setBusyAction("Training GBDT Teacher, Supervised Student, and Distilled Student...");
    try {
      const doc = await researchTrainModels({
        session_id: session.session_id,
        teacher_type: teacherType,
        n_estimators: nEstimators,
        max_depth: maxDepth,
        student_hidden_dims: [32, 16],
        temperature,
        distillation_weight: distillWeight,
        student_epochs: studentEpochs,
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Training failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunCompression = async () => {
    if (!requireDatasetSession("Compression Studio")) return;
    setErrorMsg(null);
    setBusyAction("Executing compression pipeline & inspecting ONNX artifact...");
    try {
      const doc = await researchRunCompression({
        session_id: session.session_id,
        stage_order: studioOrder,
        pruning_type: pruningType,
        pruning_ratio: pruningRatio,
        quantization_mode: quantMode,
        temperature,
        distillation_weight: distillWeight,
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Compression failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunSixStageOrders = async () => {
    if (!requireDatasetSession("6 Stage-Order Permutations")) return;
    setErrorMsg(null);
    setBusyAction("Executing all 6 stage-order permutations (KD, Structured Pruning, INT8)...");
    try {
      const doc = await researchRunStageOrders({
        session_id: session.session_id,
        pruning_ratio: pruningRatio,
        quantization_mode: quantMode === "none" ? "dynamic" : quantMode,
        temperature,
        distillation_weight: distillWeight,
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Stage-order experiment failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunScheduler = async () => {
    if (!requireDatasetSession("Validation-Driven Scheduler")) return;
    setErrorMsg(null);
    setBusyAction("Evaluating candidates on validation data under risk & device constraints...");
    try {
      const doc = await researchRunScheduler({
        session_id: session.session_id,
        cost_fp: costFp,
        cost_fn: costFn,
        b_max_kb: bMaxKb,
        t_max_ms: tMaxMs,
        m_max_mb: mMaxMb,
        epsilon_risk: epsilonRisk,
        compact_grid: compactGrid,
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Scheduler execution failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunBaselines = async () => {
    if (!requireDatasetSession("Baselines B0–B9 & P")) return;
    if (session?.dataset?.source_type === "uploaded") {
      setErrorMsg("Live B0–B9 benchmark comparison supports the 4 benchmark datasets; select a benchmark dataset in Section 02 to run B0–B9.");
      return;
    }
    setErrorMsg(null);
    setBusyAction("Running paper baselines B0-B9 and P on active dataset & seed...");
    try {
      const doc = await researchRunBaselines({
        session_id: session.session_id,
        b_max_kb: bMaxKb,
        t_max_ms: tMaxMs,
        m_max_mb: mMaxMb,
        epsilon_risk: epsilonRisk,
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Baseline comparison failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleRunBenchmark = async () => {
    if (!requireDatasetSession("Model Export & CPU Benchmark")) return;
    setErrorMsg(null);
    setBusyAction("Exporting model, verifying ONNX load, and benchmarking Desktop CPU + RSS...");
    try {
      let parsedSample: number[] | undefined = undefined;
      if (sampleInputText.trim()) {
        parsedSample = sampleInputText
          .split(",")
          .map((s) => Number(s.trim()))
          .filter((n) => !Number.isNaN(n));
      }
      const doc = await researchRunBenchmark({
        session_id: session.session_id,
        artifact_key: benchArtifactKey,
        n_warmup: 30,
        n_iterations: 200,
        sample_features: parsedSample,
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Benchmark failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleUploadRpi = async () => {
    if (!requireDatasetSession("Raspberry Pi Upload")) return;
    setErrorMsg(null);
    try {
      const doc = await researchUploadRpiMeasurement({
        session_id: session.session_id,
        device_model: rpiForm.device_model,
        os_image: rpiForm.os_image,
        cpu_governor: rpiForm.cpu_governor,
        onnxruntime_version: rpiForm.onnxruntime_version,
        median_ms: Number(rpiForm.median_ms),
        p95_ms: Number(rpiForm.p95_ms),
        peak_rss_mb: Number(rpiForm.peak_rss_mb),
        model_size_bytes: Number(rpiForm.model_size_bytes),
      });
      setSession(doc);
      await refreshHistory();
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to record Raspberry Pi measurements");
    }
  };

  const handleLoadSession = async (sessionId: string) => {
    setErrorMsg(null);
    try {
      const doc = await researchFetchSession(sessionId);
      setSession(doc);
      setActiveSection("overview");
    } catch (err: any) {
      setErrorMsg(err.message || "Could not load session");
    }
  };

  const schedSelected = session?.scheduler?.selected;
  const schedTestMetrics = session?.scheduler?.test_evaluation;
  const benchDoc = session?.benchmark;
  const compDoc = session?.compression;
  const teacherInfo = session?.training?.teacher;
  const studentKdInfo = session?.training?.student_distilled;

  return (
    <div className="min-h-screen bg-bg text-text flex flex-col">
      {/* Header */}
      <header className="sticky top-0 z-40 border-b border-border/80 bg-bg/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center space-x-3">
            <Link
              href="/"
              className="p-2 rounded-lg bg-surface-2 border border-border hover:border-lime text-muted hover:text-text transition-colors"
              title="Back to Home"
            >
              <ArrowLeft className="w-4 h-4" />
            </Link>
            <div>
              <h1 className="font-display text-base sm:text-lg font-extrabold text-text tracking-tight">
                TinyAI Research Workbench
              </h1>
              <p className="text-[11px] font-mono text-muted">
                Quantization, Pruning &amp; Distillation Pipeline for Enterprise Analytics Edge Devices
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center space-x-2 gap-y-1 text-xs font-mono">
            <button
              onClick={() => setShowBackendSetup((v) => !v)}
              className={`px-2.5 py-1 rounded border text-[11px] font-bold transition-colors ${
                backendOk
                  ? "bg-lime/10 border-lime/40 text-lime hover:bg-lime/20"
                  : "bg-magenta/15 border-magenta/50 text-magenta hover:bg-magenta/25"
              }`}
              title="Configure live FastAPI / Render backend URL"
            >
              {backendOk ? "Backend: Connected" : "Backend: Configure URL"}
            </button>
            <span className="px-2.5 py-1 rounded bg-surface-2 border border-border text-muted">
              Session:{" "}
              <strong className="text-lime">{session?.session_id || "None (Initialize in 02)"}</strong>
            </span>
            <span className="px-2.5 py-1 rounded bg-violet/15 border border-violet/40 text-violet">
              {session?.status || "PENDING_START"}
            </span>
          </div>
        </div>
      </header>

      {(showBackendSetup || !backendOk) && (
        <div className="max-w-7xl w-full mx-auto px-4 sm:px-6 pt-4">
          <div className="p-4 rounded-lg bg-surface-2 border border-amber-500/40 text-xs font-mono space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center space-x-2 text-amber-300 font-bold">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>
                  {hasPlaceholderEnvApiUrl()
                    ? "Placeholder Backend URL Detected in Build (NEXT_PUBLIC_API_URL)"
                    : "FastAPI Backend Connection"}
                </span>
              </div>
              {backendOk && (
                <button onClick={() => setShowBackendSetup(false)} className="text-muted underline">
                  Hide
                </button>
              )}
            </div>
            {backendDetail && <div className="text-magenta">{backendDetail}</div>}
            <p className="text-muted text-[11px]">
              Paste your live Render backend URL (for example <span className="text-text">https://tinyai-backend.onrender.com</span> or{" "}
              <span className="text-text">http://localhost:8000</span>) and click Connect. Note: in Vercel Project Settings → Environment Variables, replace{" "}
              <span className="text-text">https://&lt;your-render-backend-url&gt;</span> with your real Render URL and redeploy so every visitor connects automatically.
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="url"
                value={backendInput}
                onChange={(e) => setBackendInput(e.target.value)}
                placeholder="https://your-service.onrender.com"
                className="flex-1 min-w-[260px] p-2 rounded bg-surface border border-border text-text"
              />
              <button
                onClick={handleSaveBackendUrl}
                disabled={Boolean(busyAction)}
                className="px-4 py-2 rounded bg-lime text-black font-bold hover:bg-lime/90 disabled:opacity-50"
              >
                Test &amp; Connect Backend
              </button>
              <button
                onClick={handleResetBackendUrl}
                className="px-3 py-2 rounded bg-surface border border-border text-muted hover:text-text"
              >
                Reset
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Main Layout: Sidebar + Content */}
      <div className="max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Section Navigation */}
        <aside className="lg:col-span-3 space-y-2">
          <div className="glass-card p-3 space-y-1">
            <p className="text-[10px] font-mono uppercase text-muted px-2 pb-1">
              Research Workflow Sections
            </p>
            {SECTIONS.map((sec) => {
              const Icon = sec.icon;
              const active = activeSection === sec.id;
              return (
                <button
                  key={sec.id}
                  onClick={() => setActiveSection(sec.id)}
                  className={`w-full flex items-center space-x-2.5 px-3 py-2.5 rounded-lg text-left text-xs font-mono transition-colors ${
                    active
                      ? "bg-lime/15 border border-lime/50 text-lime font-bold"
                      : "text-muted hover:text-text hover:bg-surface-2"
                  }`}
                >
                  <span className="text-[10px] opacity-70">{sec.num}</span>
                  <Icon className="w-4 h-4 shrink-0" />
                  <span className="truncate">{sec.label}</span>
                </button>
              );
            })}
          </div>

          {/* Workflow Checklist */}
          <div className="glass-card p-3 space-y-2 text-[11px] font-mono">
            <p className="text-[10px] uppercase text-muted">End-to-End Progress</p>
            {[
              { label: "1. Dataset Split", done: Boolean(session?.dataset) },
              { label: "2. GBDT Teacher & Student", done: Boolean(session?.training) },
              { label: "3. Compression Studio", done: Boolean(session?.compression) },
              { label: "4. 6 Stage-Order Runs", done: Boolean(session?.stage_orders) },
              { label: "5. Risk-Aware Scheduler", done: Boolean(session?.scheduler) },
              { label: "6. Baselines B0-B9 & P", done: Boolean(session?.baselines) },
              { label: "7. Export & Benchmark", done: Boolean(session?.benchmark) },
            ].map((item) => (
              <div key={item.label} className="flex items-center justify-between">
                <span className={item.done ? "text-text" : "text-muted"}>{item.label}</span>
                {item.done ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-lime" />
                ) : (
                  <Clock className="w-3.5 h-3.5 text-muted/50" />
                )}
              </div>
            ))}
          </div>
        </aside>

        {/* Active Panel */}
        <main className="lg:col-span-9 space-y-5">
          {busyAction && (
            <div className="p-3 rounded-lg bg-violet/15 border border-violet/40 text-xs font-mono text-violet flex items-center space-x-2">
              <RefreshCw className="w-4 h-4 animate-spin" />
              <span>{busyAction}</span>
            </div>
          )}

          {errorMsg && (
            <div className="p-3 rounded-lg bg-magenta/15 border border-magenta/40 text-xs font-mono text-magenta flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>{errorMsg}</span>
              </div>
              <button onClick={() => setErrorMsg(null)} className="underline">
                Dismiss
              </button>
            </div>
          )}

          {/* 1. OVERVIEW */}
          {activeSection === "overview" && (
            <div className="space-y-5">
              <div className="glass-card p-6">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <p className="text-[11px] font-mono uppercase text-lime">
                      // 01 RESEARCH OVERVIEW &amp; LIVE STATE
                    </p>
                    <h2 className="font-display text-2xl font-bold text-text mt-1">
                      TinyAI Experimental Pipeline Dashboard
                    </h2>
                    <p className="text-xs text-muted mt-1 max-w-2xl">
                      Interactive prototype of the frozen methodology: Dataset → GBDT Teacher → Neural Student →
                      Knowledge Distillation → Physical Structured Pruning → INT8 Quantization → 6 Stage-Order
                      Runs → Validation-Driven Risk-Aware Scheduler → Baselines B0–B9/P → Export &amp; CPU Benchmarking.
                    </p>
                  </div>
                  <button
                    onClick={() => setActiveSection("dataset_training")}
                    className="px-4 py-2 rounded-lg bg-lime text-black font-mono text-xs font-bold flex items-center space-x-1.5 hover:bg-lime/90"
                  >
                    <span>Start / Configure Experiment</span>
                    <ArrowRight className="w-4 h-4" />
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
                <div className="glass-card p-4">
                  <span className="text-[10px] font-mono text-muted uppercase">Experiment Status</span>
                  <div className="text-base font-bold text-lime mt-1 font-mono">
                    {session?.status || "NOT STARTED"}
                  </div>
                  <div className="text-[11px] text-muted mt-1">
                    Seed: {session?.dataset?.random_seed ?? "Pending"}
                  </div>
                </div>

                <div className="glass-card p-4">
                  <span className="text-[10px] font-mono text-muted uppercase">Selected Dataset</span>
                  <div className="text-base font-bold text-text mt-1 truncate">
                    {session?.dataset?.name || "Pending selection"}
                  </div>
                  <div className="text-[11px] text-muted mt-1 font-mono">
                    {session?.dataset
                      ? `${session.dataset.n_train}/${session.dataset.n_val}/${session.dataset.n_test} split (${session.dataset.n_features} feats)`
                      : "Leakage-free train/val/test"}
                  </div>
                </div>

                <div className="glass-card p-4">
                  <span className="text-[10px] font-mono text-muted uppercase">Teacher &amp; Student</span>
                  <div className="text-base font-bold text-text mt-1">
                    {teacherInfo ? `${teacherInfo.model_type.toUpperCase()} (${teacherInfo.n_trees} trees)` : "Pending training"}
                  </div>
                  <div className="text-[11px] text-muted mt-1 font-mono">
                    {studentKdInfo
                      ? `${studentKdInfo.architecture} · T=${studentKdInfo.temperature}, λ=${studentKdInfo.distillation_weight}`
                      : "Compact MLP student"}
                  </div>
                </div>

                <div className="glass-card p-4">
                  <span className="text-[10px] font-mono text-muted uppercase">Best Feasible Candidate (P)</span>
                  <div className="text-base font-bold text-violet mt-1 font-mono truncate">
                    {session?.scheduler
                      ? session.scheduler.feasible
                        ? schedSelected?.config?.stage_order?.join(" → ")
                        : "INFEASIBLE (No relaxation)"
                      : "Pending scheduler"}
                  </div>
                  <div className="text-[11px] text-muted mt-1 font-mono">
                    {schedSelected
                      ? `J(c)=${schedSelected.objective_j} · ${schedSelected.size_kb} KB`
                      : "Validation-only selection"}
                  </div>
                </div>
              </div>

              {/* Metrics, Footprint, Deployment */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="glass-card p-5 space-y-2">
                  <h3 className="text-xs font-mono uppercase text-lime">Compression Configuration</h3>
                  {compDoc || schedSelected ? (
                    <div className="text-xs font-mono space-y-1">
                      <div>Order: <span className="text-text">{(schedSelected?.config?.stage_order || compDoc?.executed_stages)?.join(" → ")}</span></div>
                      <div>Pruning: <span className="text-text">{((schedSelected?.config?.pruning_ratio ?? compDoc?.pruning_ratio ?? 0) * 100).toFixed(0)}% structured</span></div>
                      <div>Quantization: <span className="text-text">{schedSelected?.config?.quantization_mode || compDoc?.quantization_mode} INT8</span></div>
                      <div>Architecture: <span className="text-text">{compDoc?.retained_architecture || `hidden=${JSON.stringify(schedSelected?.retained_hidden_dims)}`}</span></div>
                    </div>
                  ) : (
                    <p className="text-xs text-muted">Pending compression or scheduler run.</p>
                  )}
                </div>

                <div className="glass-card p-5 space-y-2">
                  <h3 className="text-xs font-mono uppercase text-lime">Predictive Metrics (Held-Out Test)</h3>
                  {schedTestMetrics || compDoc?.metrics ? (
                    <div className="text-xs font-mono grid grid-cols-2 gap-1.5">
                      <div>ROC-AUC: <strong className="text-text">{fmt((schedTestMetrics || compDoc.metrics).roc_auc)}</strong></div>
                      <div>PR-AUC: <strong className="text-text">{fmt((schedTestMetrics || compDoc.metrics).pr_auc)}</strong></div>
                      <div>F1: <strong className="text-text">{fmt((schedTestMetrics || compDoc.metrics).f1)}</strong></div>
                      <div>ECE: <strong className="text-text">{fmt((schedTestMetrics || compDoc.metrics).expected_calibration_error)}</strong></div>
                      <div>Brier: <strong className="text-text">{fmt((schedTestMetrics || compDoc.metrics).brier_score)}</strong></div>
                      <div>L_risk: <strong className="text-text">{fmt((schedTestMetrics || compDoc.metrics).l_risk)}</strong></div>
                    </div>
                  ) : (
                    <p className="text-xs text-muted">Pending held-out evaluation.</p>
                  )}
                </div>

                <div className="glass-card p-5 space-y-2">
                  <h3 className="text-xs font-mono uppercase text-lime">Footprint &amp; Measured Deployment</h3>
                  {benchDoc ? (
                    <div className="text-xs font-mono space-y-1">
                      <div>Serialized Size: <strong className="text-text">{benchDoc.serialized_size_kb} KB ({benchDoc.serialized_size_bytes} B)</strong></div>
                      <div>Median / p95 Latency: <strong className="text-text">{benchDoc.desktop_cpu_benchmark.median_ms} / {benchDoc.desktop_cpu_benchmark.p95_ms} ms</strong></div>
                      <div>Peak RSS: <strong className="text-text">{benchDoc.desktop_cpu_benchmark.peak_rss_mb} MB</strong></div>
                      <div>Raspberry Pi: <span className="text-amber">{benchDoc.raspberry_pi.status}</span></div>
                    </div>
                  ) : (
                    <p className="text-xs text-muted">Pending deployment benchmark in Section 07.</p>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* 2. DATASET & TRAINING */}
          {activeSection === "dataset_training" && (
            <div className="space-y-5">
              <div className="glass-card p-6 space-y-4">
                <h2 className="font-display text-xl font-bold">
                  02. Dataset Selection, Leakage-Free Split &amp; Teacher/Student Training
                </h2>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="space-y-3">
                    <label className="block text-xs font-mono text-muted">1. Choose Benchmark or Upload CSV</label>
                    <div className="flex space-x-2 text-xs font-mono">
                      <button
                        onClick={() => setSourceType("benchmark")}
                        className={`px-3 py-1.5 rounded border ${
                          sourceType === "benchmark" ? "border-lime bg-lime/15 text-lime" : "border-border text-muted"
                        }`}
                      >
                        Benchmark Dataset
                      </button>
                      <button
                        onClick={() => setSourceType("uploaded")}
                        className={`px-3 py-1.5 rounded border ${
                          sourceType === "uploaded" ? "border-lime bg-lime/15 text-lime" : "border-border text-muted"
                        }`}
                      >
                        Uploaded CSV
                      </button>
                    </div>

                    {sourceType === "benchmark" ? (
                      <div className="space-y-2">
                        <select
                          value={selectedDatasetId}
                          onChange={(e) => {
                            const id = e.target.value;
                            setSelectedDatasetId(id);
                            const found = BENCHMARK_DATASETS.find((d) => d.id === id);
                            if (found) setCostFn(found.defaultCostFn);
                          }}
                          className="w-full p-2.5 rounded-lg bg-surface-2 border border-border text-xs font-mono text-text"
                        >
                          {BENCHMARK_DATASETS.map((d) => (
                            <option key={d.id} value={d.id}>
                              {d.name} — {d.desc}
                            </option>
                          ))}
                        </select>
                        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                          <div>
                            <label className="text-[10px] text-muted">Sample Count</label>
                            <input
                              type="number"
                              value={nSamples}
                              min={500}
                              max={20000}
                              onChange={(e) => setNSamples(Number(e.target.value))}
                              className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                            />
                          </div>
                          <div>
                            <label className="text-[10px] text-muted">Random Seed</label>
                            <input
                              type="number"
                              value={randomSeed}
                              onChange={(e) => setRandomSeed(Number(e.target.value))}
                              className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                            />
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        <label className="flex items-center justify-center p-4 rounded-lg border border-dashed border-border hover:border-lime cursor-pointer bg-surface-2 text-xs font-mono">
                          <UploadCloud className="w-4 h-4 mr-2 text-lime" />
                          <span>{uploadedInspect ? uploadedInspect.filename : "Upload .CSV / .TSV / .JSON"}</span>
                          <input type="file" accept=".csv,.tsv,.json" onChange={handleUploadCsv} className="hidden" />
                        </label>
                        {uploadedInspect && (
                          <div className="text-xs font-mono space-y-1">
                            <div className="text-muted">
                              Rows: {uploadedInspect.rows_count} · Cols: {uploadedInspect.columns_count} · Imbalance: {uploadedInspect.imbalance_ratio}
                            </div>
                            <label className="text-[10px] text-muted block">Target Column</label>
                            <select
                              value={targetColumn}
                              onChange={(e) => setTargetColumn(e.target.value)}
                              className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                            >
                              {uploadedInspect.columns?.map((c: any) => (
                                <option key={c.name} value={c.name}>{c.name} ({c.type})</option>
                              ))}
                            </select>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="space-y-3 text-xs font-mono">
                    <label className="block text-muted">2. Leakage-Free Split &amp; Error Costs</label>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="text-[10px] text-muted">Val Split Fraction</label>
                        <input
                          type="number"
                          step="0.05"
                          min={0.1}
                          max={0.35}
                          value={valSize}
                          onChange={(e) => setValSize(Number(e.target.value))}
                          className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-muted">Test Split Fraction</label>
                        <input
                          type="number"
                          step="0.05"
                          min={0.1}
                          max={0.35}
                          value={testSize}
                          onChange={(e) => setTestSize(Number(e.target.value))}
                          className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-muted">C_FN (Missed Positive Cost)</label>
                        <input
                          type="number"
                          value={costFn}
                          min={0.1}
                          onChange={(e) => setCostFn(Number(e.target.value))}
                          className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                        />
                      </div>
                      <div>
                        <label className="text-[10px] text-muted">C_FP (False Alarm Cost)</label>
                        <input
                          type="number"
                          value={costFp}
                          min={0.1}
                          onChange={(e) => setCostFp(Number(e.target.value))}
                          className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                        />
                      </div>
                    </div>
                    <button
                      onClick={handleInitDataset}
                      disabled={Boolean(busyAction)}
                      className="w-full py-2.5 rounded-lg bg-lime text-black font-bold hover:bg-lime/90 disabled:opacity-50"
                    >
                      Prepare Leakage-Free Splits &amp; Profile
                    </button>
                  </div>
                </div>

                {session?.dataset && (
                  <div className="p-4 rounded-lg bg-surface-2 border border-border text-xs font-mono space-y-3">
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                      <div>Train Rows: <strong className="text-lime">{session.dataset.n_train}</strong></div>
                      <div>Val Rows: <strong className="text-lime">{session.dataset.n_val}</strong></div>
                      <div>Test Rows: <strong className="text-lime">{session.dataset.n_test}</strong></div>
                      <div>Imbalance: <strong className="text-text">{session.dataset.profile.imbalance_ratio}:1</strong></div>
                    </div>
                    <div className="text-muted">
                      Source: {session.dataset.metadata?.data_source} · Split: {session.dataset.metadata?.split_strategy} · Leakage-Free: {String(session.dataset.metadata?.leakage_free)}
                    </div>
                    {session.dataset.provenance && (
                      <div className="p-3 rounded bg-surface border border-border/80 space-y-1 text-[11px]">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={`px-2 py-0.5 rounded font-bold ${session.dataset.provenance.is_synthetic ? "bg-amber-500/20 text-amber-300 border border-amber-500/40" : "bg-lime/20 text-lime border border-lime/40"}`}>
                            {session.dataset.provenance.is_synthetic ? "SYNTHETIC / PROCEDURAL DATA (UNVERIFIED PUBLIC CSV)" : "REAL DATASET VERIFIED"}
                          </span>
                          <span className="text-muted">License: {session.dataset.provenance.license}</span>
                          <span className="text-muted">Duplicates Dropped: {session.dataset.provenance.duplicate_rows_dropped ?? 0}</span>
                          <span className="text-muted">Missing Cells: {session.dataset.provenance.missing_cells_total ?? 0}</span>
                        </div>
                        <div className="text-muted break-all">
                          Citation: {session.dataset.provenance.source_citation} · Checksum: {String(session.dataset.provenance.dataset_checksum_sha256 || "").slice(0, 16)}... · Split SHA: {String(session.dataset.provenance.split_indices_sha256 || "").slice(0, 16)}...
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Teacher & Student Training */}
              <div className="glass-card p-6 space-y-4">
                <h3 className="font-display text-lg font-bold">
                  GBDT Teacher &amp; Compact Tabular MLP Student Training (Knowledge Distillation)
                </h3>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
                  <div>
                    <label className="text-[10px] text-muted">GBDT Teacher</label>
                    <select
                      value={teacherType}
                      onChange={(e) => setTeacherType(e.target.value as any)}
                      className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                    >
                      <option value="lightgbm">LightGBM</option>
                      <option value="xgboost">XGBoost</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-[10px] text-muted">Trees (n_estimators)</label>
                    <input
                      type="number"
                      value={nEstimators}
                      onChange={(e) => setNEstimators(Number(e.target.value))}
                      className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-muted">Max Depth</label>
                    <input
                      type="number"
                      value={maxDepth}
                      onChange={(e) => setMaxDepth(Number(e.target.value))}
                      className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-muted">Distillation Temp (T): {temperature}</label>
                    <input
                      type="range"
                      min={1.0}
                      max={6.0}
                      step={0.25}
                      value={temperature}
                      onChange={(e) => setTemperature(Number(e.target.value))}
                      className="w-full accent-lime"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-muted">KD Loss Weight (λ): {distillWeight}</label>
                    <input
                      type="range"
                      min={0.0}
                      max={1.0}
                      step={0.05}
                      value={distillWeight}
                      onChange={(e) => setDistillWeight(Number(e.target.value))}
                      className="w-full accent-lime"
                    />
                  </div>
                  <div>
                    <label className="text-[10px] text-muted">Student Epochs</label>
                    <input
                      type="number"
                      value={studentEpochs}
                      onChange={(e) => setStudentEpochs(Number(e.target.value))}
                      className="w-full p-2 rounded bg-surface-2 border border-border text-text"
                    />
                  </div>
                </div>

                <button
                  onClick={handleTrainModels}
                  disabled={Boolean(busyAction)}
                  className={`px-5 py-2.5 rounded-lg bg-violet text-white font-mono text-xs font-bold hover:bg-violet/90 disabled:opacity-50 ${!session?.dataset ? "opacity-75" : ""}`}
                >
                  Train GBDT Teacher + Supervised Student + Distilled Student
                </button>

                {session?.training && (
                  <div className="space-y-3 pt-2">
                    <div className="text-[11px] font-mono text-muted">
                      Logit Interface: {session.training.teacher.logit_interface}
                    </div>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs font-mono border border-border">
                        <thead className="bg-surface-2 text-muted">
                          <tr>
                            <th className="p-2.5">Model</th>
                            <th className="p-2.5">ROC-AUC</th>
                            <th className="p-2.5">PR-AUC</th>
                            <th className="p-2.5">F1</th>
                            <th className="p-2.5">ECE</th>
                            <th className="p-2.5">Size (KB)</th>
                            <th className="p-2.5">p95 (ms)</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-border">
                          {[
                            { label: `B0 Teacher (${session.training.teacher.model_type})`, m: session.training.teacher.metrics },
                            { label: "B1 Student (No KD)", m: session.training.student_supervised.metrics },
                            { label: `B2 Distilled Student (T=${session.training.student_distilled.temperature}, λ=${session.training.student_distilled.distillation_weight})`, m: session.training.student_distilled.metrics },
                          ].map((row) => (
                            <tr key={row.label}>
                              <td className="p-2.5 text-text">{row.label}</td>
                              <td className="p-2.5">{fmt(row.m.roc_auc)}</td>
                              <td className="p-2.5 text-lime">{fmt(row.m.pr_auc)}</td>
                              <td className="p-2.5">{fmt(row.m.f1)}</td>
                              <td className="p-2.5">{fmt(row.m.expected_calibration_error)}</td>
                              <td className="p-2.5">{row.m.model_size_kb}</td>
                              <td className="p-2.5">{row.m.latency_p95_ms}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 3. COMPRESSION STUDIO */}
          {activeSection === "compression_studio" && (
            <div className="glass-card p-6 space-y-5">
              <div>
                <h2 className="font-display text-xl font-bold">03. Compression Studio</h2>
                <p className="text-xs text-muted mt-1">
                  Execute real Knowledge Distillation, Physical Structured Unit Pruning (rebuilds smaller dense layers),
                  and INT8 Quantization. Inspect retained architecture, parameter counts, sparsity, and ONNX export status.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                <div>
                  <label className="text-[10px] text-muted">Stage Order</label>
                  <select
                    value={studioOrder.join(",")}
                    onChange={(e) => setStudioOrder(e.target.value.split(","))}
                    className="w-full p-2.5 rounded bg-surface-2 border border-border text-text"
                  >
                    {ALL_SIX_PERMUTATIONS.map((p) => (
                      <option key={p.join(",")} value={p.join(",")}>
                        {p.join(" → ")}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="text-[10px] text-muted">Pruning Mode</label>
                  <select
                    value={pruningType}
                    onChange={(e) => setPruningType(e.target.value as any)}
                    className="w-full p-2.5 rounded bg-surface-2 border border-border text-text"
                  >
                    <option value="structured_neurons">Physical Structured Unit Removal (Rebuilds Dense Layers)</option>
                    <option value="unstructured_magnitude">Unstructured L1 Zero-Masking (Zeroes Weights Only)</option>
                  </select>
                </div>

                <div>
                  <label className="text-[10px] text-muted">Pruning Ratio (ρ): {(pruningRatio * 100).toFixed(0)}%</label>
                  <input
                    type="range"
                    min={0}
                    max={0.75}
                    step={0.05}
                    value={pruningRatio}
                    onChange={(e) => setPruningRatio(Number(e.target.value))}
                    className="w-full accent-lime"
                  />
                </div>

                <div>
                  <label className="text-[10px] text-muted">INT8 Quantization Mode</label>
                  <select
                    value={quantMode}
                    onChange={(e) => setQuantMode(e.target.value as any)}
                    className="w-full p-2.5 rounded bg-surface-2 border border-border text-text"
                  >
                    <option value="dynamic">Dynamic INT8 (QInt8 per-channel)</option>
                    <option value="static">Static INT8 (QDQ calibrated on train split)</option>
                    <option value="none">FP32 (No Quantization)</option>
                  </select>
                </div>
              </div>

              {!session?.dataset && (
                <div className="p-3 rounded-lg bg-surface-2 border border-amber-500/40 text-xs font-mono flex flex-wrap items-center justify-between gap-2">
                  <span className="text-amber-300">Prerequisite: Initialize a dataset split in Section 02 first.</span>
                  <button
                    onClick={() => setActiveSection("dataset_training")}
                    className="px-3 py-1 rounded bg-lime text-black font-bold"
                  >
                    Go to 02. Dataset &amp; Training
                  </button>
                </div>
              )}

              <button
                onClick={handleRunCompression}
                disabled={Boolean(busyAction)}
                className={`px-5 py-2.5 rounded-lg bg-lime text-black font-mono text-xs font-bold hover:bg-lime/90 disabled:opacity-50 ${!session?.dataset ? "opacity-75" : ""}`}
              >
                Run Compression &amp; Inspect Exported Model
              </button>

              {compDoc && (
                <div className="space-y-4 pt-2">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                    <div className="p-3 rounded bg-surface-2 border border-border">
                      <span className="text-[10px] text-muted block">Retained Architecture</span>
                      <strong className="text-lime">{compDoc.retained_architecture}</strong>
                    </div>
                    <div className="p-3 rounded bg-surface-2 border border-border">
                      <span className="text-[10px] text-muted block">Params / Nonzero</span>
                      <strong className="text-text">{compDoc.parameter_count} / {compDoc.nonzero_count}</strong>
                    </div>
                    <div className="p-3 rounded bg-surface-2 border border-border">
                      <span className="text-[10px] text-muted block">Weight Sparsity</span>
                      <strong className="text-text">{(compDoc.sparsity * 100).toFixed(1)}%</strong>
                    </div>
                    <div className="p-3 rounded bg-surface-2 border border-border">
                      <span className="text-[10px] text-muted block">Serialized Size</span>
                      <strong className="text-text">{compDoc.serialized_size_kb} KB ({compDoc.serialized_size_bytes} B)</strong>
                    </div>
                  </div>

                  <div className="p-4 rounded-lg bg-surface-2 border border-border text-xs font-mono space-y-1.5">
                    <div className="flex items-center space-x-2">
                      {compDoc.export_success ? (
                        <CheckCircle2 className="w-4 h-4 text-lime" />
                      ) : (
                        <XCircle className="w-4 h-4 text-magenta" />
                      )}
                      <span>
                        Export Status: <strong>{compDoc.export_success ? "VERIFIED ONNX LOAD" : "FAILED"}</strong> · {compDoc.pruning_label}
                      </span>
                    </div>
                    <div className="text-muted">
                      INT8 Ops: {compDoc.operator_report.int8_op_count} · FP Fallback Ops: {JSON.stringify(compDoc.operator_report.fp_fallback_ops)} · ROC-AUC: {fmt(compDoc.metrics.roc_auc)} · PR-AUC: {fmt(compDoc.metrics.pr_auc)} · p95: {compDoc.metrics.latency_p95_ms} ms
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 4. PIPELINE EXPERIMENTS (ALL 6 PERMUTATIONS) */}
          {activeSection === "pipeline_experiments" && (
            <div className="glass-card p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="font-display text-xl font-bold">
                    04. Six Stage-Order Permutation Experiments
                  </h2>
                  <p className="text-xs text-muted mt-1">
                    Executes all 6 permutations of {"{KD, Structured Pruning, INT8 Quantization}"} with STE QAT
                    and fixed post-stage fine-tuning (ρ={(pruningRatio * 100).toFixed(0)}%, T={temperature}, λ={distillWeight}, {quantMode === "none" ? "dynamic" : quantMode} INT8).
                  </p>
                </div>
                <button
                  onClick={handleRunSixStageOrders}
                  disabled={Boolean(busyAction)}
                  className={`px-4 py-2.5 rounded-lg bg-lime text-black font-mono text-xs font-bold hover:bg-lime/90 disabled:opacity-50 ${!session?.dataset ? "opacity-75" : ""}`}
                >
                  Execute All 6 Permutations
                </button>
              </div>

              {session?.stage_orders?.results ? (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono border border-border">
                    <thead className="bg-surface-2 text-muted">
                      <tr>
                        <th className="p-2.5">#</th>
                        <th className="p-2.5">Stage Order</th>
                        <th className="p-2.5">Status</th>
                        <th className="p-2.5">Hidden Dims</th>
                        <th className="p-2.5">ROC-AUC</th>
                        <th className="p-2.5">PR-AUC</th>
                        <th className="p-2.5">Val L_risk</th>
                        <th className="p-2.5">Size (KB)</th>
                        <th className="p-2.5">p95 (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border">
                      {session.stage_orders.results.map((r: any) => (
                        <tr key={r.order_index}>
                          <td className="p-2.5 text-muted">{r.order_index}</td>
                          <td className="p-2.5 text-text">{r.stage_order?.join(" → ")}</td>
                          <td className="p-2.5 text-lime">{r.status}</td>
                          <td className="p-2.5">{JSON.stringify(r.retained_hidden_dims)}</td>
                          <td className="p-2.5">{fmt(r.metrics?.roc_auc)}</td>
                          <td className="p-2.5 text-lime">{fmt(r.metrics?.pr_auc)}</td>
                          <td className="p-2.5">{fmt(r.val_l_risk)}</td>
                          <td className="p-2.5">{r.metrics?.model_size_kb}</td>
                          <td className="p-2.5">{r.metrics?.latency_p95_ms}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="text-xs font-mono text-muted">
                  Pending execution — click &ldquo;Execute All 6 Permutations&rdquo; to train, prune, quantize, export, and measure each ordering.
                </p>
              )}
            </div>
          )}

          {/* 5. ADAPTIVE SCHEDULER */}
          {activeSection === "adaptive_scheduler" && (
            <div className="glass-card p-6 space-y-5">
              <div>
                <h2 className="font-display text-xl font-bold">
                  05. Risk-Aware Validation-Driven Scheduler (Method P)
                </h2>
                <p className="text-xs text-muted mt-1">
                  Evaluates finite candidate configurations strictly on validation data, rejects candidates violating
                  risk or device constraints, ranks feasible candidates by Eq. 1 J(c), and tests ONLY the selected
                  candidate on held-out test data.
                </p>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
                <div>
                  <label className="text-[10px] text-muted">False Positive Cost (C_FP)</label>
                  <input type="number" step="0.5" value={costFp} onChange={(e) => setCostFp(Number(e.target.value))} className="w-full p-2 rounded bg-surface-2 border border-border text-text" />
                </div>
                <div>
                  <label className="text-[10px] text-muted">False Negative Cost (C_FN)</label>
                  <input type="number" step="1" value={costFn} onChange={(e) => setCostFn(Number(e.target.value))} className="w-full p-2 rounded bg-surface-2 border border-border text-text" />
                </div>
                <div>
                  <label className="text-[10px] text-muted">Max Risk Degradation (ε)</label>
                  <input type="number" step="0.1" value={epsilonRisk} onChange={(e) => setEpsilonRisk(Number(e.target.value))} className="w-full p-2 rounded bg-surface-2 border border-border text-text" />
                </div>
                <div>
                  <label className="text-[10px] text-muted">Max Model Size B_max (KB)</label>
                  <input type="number" step="0.5" value={bMaxKb} onChange={(e) => setBMaxKb(Number(e.target.value))} className="w-full p-2 rounded bg-surface-2 border border-border text-text" />
                </div>
                <div>
                  <label className="text-[10px] text-muted">Max p95 Latency t_max (ms)</label>
                  <input type="number" step="0.1" value={tMaxMs} onChange={(e) => setTMaxMs(Number(e.target.value))} className="w-full p-2 rounded bg-surface-2 border border-border text-text" />
                </div>
                <div>
                  <label className="text-[10px] text-muted">Max Peak RAM M_max (MB)</label>
                  <input type="number" step="32" value={mMaxMb} onChange={(e) => setMMaxMb(Number(e.target.value))} className="w-full p-2 rounded bg-surface-2 border border-border text-text" />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
                <label className="flex items-center space-x-2 text-muted">
                  <input type="checkbox" checked={compactGrid} onChange={(e) => setCompactGrid(e.target.checked)} />
                  <span>Compact 12-candidate grid (6 orders × 2 settings; uncheck for 18-candidate grid)</span>
                </label>
                <button
                  onClick={handleRunScheduler}
                  disabled={Boolean(busyAction)}
                  className={`px-5 py-2.5 rounded-lg bg-lime text-black font-bold hover:bg-lime/90 disabled:opacity-50 ${!session?.dataset ? "opacity-75" : ""}`}
                >
                  Run Validation-Driven Selection
                </button>
              </div>

              {session?.scheduler && (
                <div className="space-y-4">
                  {session.scheduler.feasible ? (
                    <div className="p-4 rounded-lg bg-lime/10 border border-lime/40 text-xs font-mono space-y-1.5">
                      <div className="font-bold text-lime">
                        SELECTED CANDIDATE (P): {schedSelected.config.candidate_id} — {schedSelected.config.stage_order.join(" → ")}
                      </div>
                      <div>
                        Feasible: {session.scheduler.n_feasible}/{session.scheduler.n_total} · J(c)={schedSelected.objective_j} ·
                        Val L_risk={schedSelected.val_l_risk} (Teacher Val L_risk={session.scheduler.teacher_val_l_risk}) ·
                        Size={schedSelected.size_kb} KB · Val p95={schedSelected.t95_ms} ms
                      </div>
                      {schedTestMetrics && (
                        <div className="text-text pt-1">
                          Held-Out Test (Evaluated Once Post-Selection): ROC-AUC={fmt(schedTestMetrics.roc_auc)} · PR-AUC={fmt(schedTestMetrics.pr_auc)} · F1={fmt(schedTestMetrics.f1)} · ECE={fmt(schedTestMetrics.expected_calibration_error)} · Test L_risk={fmt(schedTestMetrics.l_risk)}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="p-4 rounded-lg bg-magenta/15 border border-magenta/50 text-xs font-mono space-y-1">
                      <div className="font-bold text-magenta">
                        INFEASIBLE: 0/{session.scheduler.n_total} candidates satisfied all constraints (constraints were NOT relaxed).
                      </div>
                      <div className="text-muted">
                        Violations: {session.scheduler.infeasibility_reasons?.join(" | ")}
                      </div>
                    </div>
                  )}

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono border border-border">
                      <thead className="bg-surface-2 text-muted">
                        <tr>
                          <th className="p-2">Candidate</th>
                          <th className="p-2">Order</th>
                          <th className="p-2">ρ / Quant</th>
                          <th className="p-2">Val PR-AUC</th>
                          <th className="p-2">Val L_risk</th>
                          <th className="p-2">Size (KB)</th>
                          <th className="p-2">p95 (ms)</th>
                          <th className="p-2">J(c)</th>
                          <th className="p-2">Feasible</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border">
                        {session.scheduler.candidates.map((c: any) => {
                          const isSel = schedSelected?.config?.candidate_id === c.config.candidate_id;
                          return (
                            <tr key={c.config.candidate_id} className={isSel ? "bg-lime/10 font-bold" : ""}>
                              <td className="p-2">{c.config.candidate_id}</td>
                              <td className="p-2">{c.config.stage_order.map((s: string) => s[0].toUpperCase()).join("→")}</td>
                              <td className="p-2">{(c.config.pruning_ratio * 100).toFixed(0)}% / {c.config.quantization_mode}</td>
                              <td className="p-2">{fmt(c.val_pr_auc)}</td>
                              <td className="p-2">{fmt(c.val_l_risk)}</td>
                              <td className="p-2">{c.size_kb}</td>
                              <td className="p-2">{c.t95_ms}</td>
                              <td className="p-2">{fmt(c.objective_j)}</td>
                              <td className="p-2">
                                {c.feasible ? (
                                  <span className="text-lime">PASS</span>
                                ) : (
                                  <span className="text-magenta" title={c.constraint_violations.join("; ")}>
                                    REJECTED
                                  </span>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 6. MODEL COMPARISON (B0-B9 & P) */}
          {activeSection === "model_comparison" && (
            <div className="space-y-5">
              <div className="glass-card p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="font-display text-xl font-bold">
                      06. Research Baseline Comparison (B0–B9 &amp; P)
                    </h2>
                    <p className="text-xs text-muted mt-1">
                      Compares all 11 paper methods on actual executed records across ROC-AUC, PR-AUC, F1, Brier, ECE, Size, p95 Latency, and Peak RAM.
                    </p>
                  </div>
                  <button
                    onClick={handleRunBaselines}
                    disabled={Boolean(busyAction)}
                    className={`px-4 py-2.5 rounded-lg bg-lime text-black font-mono text-xs font-bold hover:bg-lime/90 disabled:opacity-50 ${!session?.dataset ? "opacity-75" : ""}`}
                  >
                    Run Live B0–B9 &amp; P Comparison
                  </button>
                </div>

                {session?.baselines?.rows ? (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono border border-border">
                      <thead className="bg-surface-2 text-muted">
                        <tr>
                          <th className="p-2">ID</th>
                          <th className="p-2">Method</th>
                          <th className="p-2">ROC-AUC</th>
                          <th className="p-2">PR-AUC</th>
                          <th className="p-2">F1</th>
                          <th className="p-2">Brier</th>
                          <th className="p-2">ECE</th>
                          <th className="p-2">Size (KB)</th>
                          <th className="p-2">p95 (ms)</th>
                          <th className="p-2">RAM (MB)</th>
                          <th className="p-2">Feasible</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border">
                        {session.baselines.rows.map((r: any) => (
                          <tr key={r.method} className={r.method === "P" ? "bg-lime/10 font-bold" : ""}>
                            <td className="p-2 text-lime">{r.method}</td>
                            <td className="p-2">{r.model_name}</td>
                            <td className="p-2">{fmt(r.roc_auc)}</td>
                            <td className="p-2">{fmt(r.pr_auc)}</td>
                            <td className="p-2">{fmt(r.f1)}</td>
                            <td className="p-2">{fmt(r.brier_score)}</td>
                            <td className="p-2">{fmt(r.ece)}</td>
                            <td className="p-2">{r.model_size_kb ?? "—"}</td>
                            <td className="p-2">{r.p95_latency_ms ?? "—"}</td>
                            <td className="p-2">{r.peak_memory_mb ?? "—"}</td>
                            <td className="p-2">{r.feasible ? "YES" : "NO"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="text-xs font-mono text-muted">
                    No live B0–B9 run executed for this session yet. Click &ldquo;Run Live B0–B9 &amp; P Comparison&rdquo; (or inspect the persisted 5-seed benchmark suite below).
                  </p>
                )}
              </div>

              {multiseedData && (
                <div className="glass-card p-6 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="font-display text-base font-bold">
                      Persisted {multiseedData.seeds?.length || 10}-Seed Benchmark Results ({multiseedData.seeds?.join(", ")})
                    </h3>
                    <span className="text-[11px] font-mono text-muted">
                      Generated: {multiseedData.generated_at} (Measured on Synthetic Benchmark Datasets)
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-[11px] font-mono border border-border">
                      <thead className="bg-surface-2 text-muted">
                        <tr>
                          <th className="p-2">Dataset</th>
                          <th className="p-2">Method</th>
                          <th className="p-2">ROC-AUC</th>
                          <th className="p-2">PR-AUC</th>
                          <th className="p-2">F1</th>
                          <th className="p-2">Brier / ECE</th>
                          <th className="p-2">Size (KB)</th>
                          <th className="p-2">p95 (ms)</th>
                          <th className="p-2">Feasible</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border">
                        {Object.entries(multiseedData.table_v || {}).map(([ds, methods]: [string, any]) =>
                          Object.entries(methods).map(([m, st]: [string, any]) => (
                            <tr key={`${ds}_${m}`} className={m === "P" ? "bg-lime/5" : ""}>
                              <td className="p-2 text-muted">{ds}</td>
                              <td className="p-2 text-text font-bold">{m}</td>
                              <td className="p-2">{st.infeasible_all ? "INFEASIBLE" : `${st.roc_auc.mean} ± ${st.roc_auc.std}`}</td>
                              <td className="p-2">{st.infeasible_all ? "—" : `${st.pr_auc.mean} ± ${st.pr_auc.std}`}</td>
                              <td className="p-2">{st.infeasible_all ? "—" : `${st.f1.mean} ± ${st.f1.std}`}</td>
                              <td className="p-2">{st.infeasible_all ? "—" : `${st.brier_score.mean} / ${st.ece.mean}`}</td>
                              <td className="p-2">{st.infeasible_all ? "—" : st.size_kb.mean}</td>
                              <td className="p-2">{st.infeasible_all ? "—" : st.p95_latency_ms.mean}</td>
                              <td className="p-2">{st.n_feasible}/{st.n_runs}</td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 7. DEPLOYMENT & BENCHMARKING */}
          {activeSection === "deployment_benchmarking" && (
            <div className="space-y-5">
              <div className="glass-card p-6 space-y-4">
                <h2 className="font-display text-xl font-bold">
                  07. Model Export, ONNX Inference Verification &amp; Hardware Benchmarking
                </h2>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                  <div>
                    <label className="text-[10px] text-muted">Model Artifact to Export &amp; Benchmark</label>
                    <select
                      value={benchArtifactKey}
                      onChange={(e) => setBenchArtifactKey(e.target.value as any)}
                      className="w-full p-2.5 rounded bg-surface-2 border border-border text-text"
                    >
                      <option value="selected">Scheduler Selected Model (P)</option>
                      <option value="compressed">Compression Studio Model</option>
                    </select>
                  </div>
                  <div>
                    <label className="text-[10px] text-muted">
                      Optional Sample Feature Vector (comma-separated; blank = first test row)
                    </label>
                    <input
                      type="text"
                      placeholder="e.g. 0.1, -0.4, 1.2, ..."
                      value={sampleInputText}
                      onChange={(e) => setSampleInputText(e.target.value)}
                      className="w-full p-2.5 rounded bg-surface-2 border border-border text-text"
                    />
                  </div>
                </div>

                <button
                  onClick={handleRunBenchmark}
                  disabled={Boolean(busyAction)}
                  className={`px-5 py-2.5 rounded-lg bg-lime text-black font-mono text-xs font-bold hover:bg-lime/90 disabled:opacity-50 ${!session ? "opacity-75" : ""}`}
                >
                  Export Model, Verify ONNX Load &amp; Run Desktop CPU Benchmark
                </button>

                {benchDoc && (
                  <div className="space-y-4 pt-2">
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                      <div className="p-3 rounded bg-surface-2 border border-border">
                        <span className="text-[10px] text-muted block">ONNX Verification</span>
                        <strong className="text-lime">{benchDoc.onnx_load_verified ? "LOADED & VALID" : "FAILED"}</strong>
                      </div>
                      <div className="p-3 rounded bg-surface-2 border border-border">
                        <span className="text-[10px] text-muted block">Serialized Size</span>
                        <strong className="text-text">{benchDoc.serialized_size_kb} KB ({benchDoc.serialized_size_bytes} B)</strong>
                      </div>
                      <div className="p-3 rounded bg-surface-2 border border-border">
                        <span className="text-[10px] text-muted block">Median / p95 Latency</span>
                        <strong className="text-text">{benchDoc.desktop_cpu_benchmark.median_ms} / {benchDoc.desktop_cpu_benchmark.p95_ms} ms</strong>
                      </div>
                      <div className="p-3 rounded bg-surface-2 border border-border">
                        <span className="text-[10px] text-muted block">Peak Process RSS</span>
                        <strong className="text-text">{benchDoc.desktop_cpu_benchmark.peak_rss_mb} MB</strong>
                      </div>
                    </div>

                    <div className="p-4 rounded bg-surface-2 border border-border text-xs font-mono space-y-1">
                      <div>
                        Sample Inference Output: Prob = <strong className="text-lime">{benchDoc.sample_inference.probability}</strong> · Predicted Class = <strong>{benchDoc.sample_inference.predicted_class}</strong>
                      </div>
                      <div className="text-muted">
                        Runtime: {benchDoc.hardware_and_runtime.onnxruntime_version} ({benchDoc.hardware_and_runtime.provider}) · OS: {benchDoc.hardware_and_runtime.platform} · CPU: {benchDoc.hardware_and_runtime.processor || benchDoc.hardware_and_runtime.machine}
                      </div>
                      <div className="text-muted">
                        Protocol: {benchDoc.desktop_cpu_benchmark.protocol} · Memory Tool: {benchDoc.desktop_cpu_benchmark.memory_tool}
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-2 text-xs font-mono">
                      <a
                        href={resolveApiUrl(benchDoc.downloads.package_zip_url)}
                        download
                        className="px-4 py-2 rounded-lg bg-lime text-black font-bold flex items-center space-x-1.5"
                      >
                        <Package className="w-4 h-4" />
                        <span>Download Complete Deployment ZIP</span>
                      </a>
                      <a
                        href={resolveApiUrl(benchDoc.downloads.onnx_url)}
                        download
                        className="px-4 py-2 rounded-lg bg-surface-2 border border-border hover:border-lime text-text flex items-center space-x-1.5"
                      >
                        <Download className="w-4 h-4 text-lime" />
                        <span>Download model.onnx</span>
                      </a>
                      <a
                        href={getRpiScriptDownloadUrl(session?.dataset?.n_features || 30)}
                        download
                        className="px-4 py-2 rounded-lg bg-surface-2 border border-border hover:border-violet text-text flex items-center space-x-1.5"
                      >
                        <FileCode className="w-4 h-4 text-violet" />
                        <span>Download Raspberry Pi Runner Script</span>
                      </a>
                    </div>
                  </div>
                )}
              </div>

              {/* Honest Physical Raspberry Pi Section */}
              <div className="glass-card p-6 space-y-3">
                <h3 className="font-display text-base font-bold">
                  Raspberry Pi Physical Hardware Benchmarking
                </h3>
                <p className="text-xs text-muted">
                  Physical Raspberry Pi measurements are recorded only from actual ARM hardware runs. Simulation
                  values are never substituted.
                </p>

                {session?.rpi_benchmark ? (
                  <div className="p-3 rounded bg-lime/10 border border-lime/40 text-xs font-mono">
                    Measured on {session.rpi_benchmark.device_model} ({session.rpi_benchmark.os_image}):
                    Median = {session.rpi_benchmark.median_ms} ms, p95 = {session.rpi_benchmark.p95_ms} ms,
                    Peak RSS = {session.rpi_benchmark.peak_rss_mb} MB
                  </div>
                ) : (
                  <div className="p-3 rounded bg-amber/10 border border-amber/40 text-xs font-mono text-amber">
                    Status: PENDING_PHYSICAL_HARDWARE — Run `tinyai_rpi_benchmark.py model.onnx` on your Raspberry Pi and enter its measured output below.
                  </div>
                )}

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
                  <input placeholder="Device Model" value={rpiForm.device_model} onChange={(e) => setRpiForm({ ...rpiForm, device_model: e.target.value })} className="p-2 rounded bg-surface-2 border border-border" />
                  <input placeholder="OS Image" value={rpiForm.os_image} onChange={(e) => setRpiForm({ ...rpiForm, os_image: e.target.value })} className="p-2 rounded bg-surface-2 border border-border" />
                  <input placeholder="Median (ms)" value={rpiForm.median_ms} onChange={(e) => setRpiForm({ ...rpiForm, median_ms: e.target.value })} className="p-2 rounded bg-surface-2 border border-border" />
                  <input placeholder="p95 (ms)" value={rpiForm.p95_ms} onChange={(e) => setRpiForm({ ...rpiForm, p95_ms: e.target.value })} className="p-2 rounded bg-surface-2 border border-border" />
                  <input placeholder="Peak RSS (MB)" value={rpiForm.peak_rss_mb} onChange={(e) => setRpiForm({ ...rpiForm, peak_rss_mb: e.target.value })} className="p-2 rounded bg-surface-2 border border-border" />
                  <input placeholder="Model Size (bytes)" value={rpiForm.model_size_bytes} onChange={(e) => setRpiForm({ ...rpiForm, model_size_bytes: e.target.value })} className="p-2 rounded bg-surface-2 border border-border" />
                  <button
                    onClick={handleUploadRpi}
                    disabled={!session || !rpiForm.median_ms || !rpiForm.p95_ms}
                    className="col-span-2 py-2 rounded bg-surface-2 border border-lime/50 text-lime font-bold disabled:opacity-40"
                  >
                    Record Physical Raspberry Pi Measurement
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* 8. ABLATIONS & STATISTICAL ANALYSIS */}
          {activeSection === "ablation_statistics" && (
            <div className="space-y-5">
              <div className="glass-card p-6 space-y-4">
                <h2 className="font-display text-xl font-bold">
                  08. Ablation Studies &amp; Statistical Analysis
                </h2>
                {!multiseedData ? (
                  <p className="text-xs font-mono text-muted">
                    EXPERIMENT UNAVAILABLE — NO VERIFIED RESULT. Run `python scripts/generate_benchmarks.py` to generate multi-seed ablation and statistical tables.
                  </p>
                ) : (
                  <div className="space-y-6">
                    <div>
                      <h3 className="text-xs font-mono uppercase text-lime mb-2">
                        Paired Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction ({multiseedData.seeds?.length} paired seeds)
                      </h3>
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-[11px] font-mono border border-border">
                          <thead className="bg-surface-2 text-muted">
                            <tr>
                              <th className="p-2">Comparison</th>
                              <th className="p-2">Dataset</th>
                              <th className="p-2">Pairs</th>
                              <th className="p-2">Mean Diff</th>
                              <th className="p-2">W/T/L</th>
                              <th className="p-2">Effect d</th>
                              <th className="p-2">p-value</th>
                              <th className="p-2">Holm p-value</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-border">
                            {Object.entries(multiseedData.statistical_tests || {}).map(([compName, dsMap]: [string, any]) =>
                              Object.entries(dsMap || {}).map(([ds, st]: [string, any]) => (
                                <tr key={`${compName}_${ds}`}>
                                  <td className="p-2 text-lime">{compName}</td>
                                  <td className="p-2">{ds}</td>
                                  <td className="p-2">{st.n_pairs}</td>
                                  <td className="p-2">{st.mean_diff}</td>
                                  <td className="p-2">{st.wins}/{st.ties}/{st.losses}</td>
                                  <td className="p-2">{st.effect_size_paired_d}</td>
                                  <td className="p-2">{st.p_value}</td>
                                  <td className="p-2">{st.p_value_holm}</td>
                                </tr>
                              ))
                            )}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    {multiseedData.extra_ablations?.scheduler_ablation && (
                      <div>
                        <h3 className="text-xs font-mono uppercase text-lime mb-2">
                          Ablation F — Scheduler Term &amp; Descriptor Ablation
                        </h3>
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-[11px] font-mono border border-border">
                            <thead className="bg-surface-2 text-muted">
                              <tr>
                                <th className="p-2">Dataset</th>
                                <th className="p-2">Variant</th>
                                <th className="p-2">Feasible</th>
                                <th className="p-2">Test ROC-AUC</th>
                                <th className="p-2">Test PR-AUC</th>
                                <th className="p-2">Test L_risk</th>
                                <th className="p-2">Size (KB)</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-border">
                              {multiseedData.extra_ablations.scheduler_ablation.map((row: any, idx: number) => (
                                <tr key={idx}>
                                  <td className="p-2">{row.dataset_id}</td>
                                  <td className="p-2 text-text">{row.variant}</td>
                                  <td className="p-2">{row.n_feasible}</td>
                                  <td className="p-2">{row.test_roc_auc ?? "—"}</td>
                                  <td className="p-2 text-lime">{row.test_pr_auc ?? "—"}</td>
                                  <td className="p-2">{row.test_l_risk ?? "—"}</td>
                                  <td className="p-2">{row.size_kb ?? "—"}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {multiseedData.extra_ablations?.runtime_sensitivity && (
                      <div>
                        <h3 className="text-xs font-mono uppercase text-lime mb-2">
                          Ablation E — Runtime Sensitivity (FP32 vs Dynamic/Static INT8 + Operator Coverage)
                        </h3>
                        <div className="overflow-x-auto">
                          <table className="w-full text-left text-[11px] font-mono border border-border">
                            <thead className="bg-surface-2 text-muted">
                              <tr>
                                <th className="p-2">Dataset</th>
                                <th className="p-2">Runtime Artifact</th>
                                <th className="p-2">PR-AUC</th>
                                <th className="p-2">Size (KB)</th>
                                <th className="p-2">p95 (ms)</th>
                                <th className="p-2">INT8 Ops</th>
                                <th className="p-2">FP Fallback Ops</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-border">
                              {multiseedData.extra_ablations.runtime_sensitivity.map((row: any, idx: number) => (
                                <tr key={idx}>
                                  <td className="p-2">{row.dataset_id}</td>
                                  <td className="p-2 text-text">{row.variant}</td>
                                  <td className="p-2 text-lime">{row.pr_auc}</td>
                                  <td className="p-2">{row.size_kb}</td>
                                  <td className="p-2">{row.p95_latency_ms}</td>
                                  <td className="p-2">{row.int8_ops}</td>
                                  <td className="p-2">{JSON.stringify(row.fp_fallback_ops)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 9. RESEARCH EVIDENCE CENTRE */}
          {activeSection === "evidence_centre" && (
            <div className="space-y-5">
              <div className="glass-card p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="font-display text-xl font-bold">
                      09. Research Evidence Centre
                    </h2>
                    <p className="text-xs text-muted mt-1">
                      Auditable tables, raw JSONL logs, checksums, provenance manifests, and PNG figures generated strictly from measured runs.
                    </p>
                  </div>
                  {evidenceManifest?.bundle_available && (
                    <a
                      href={resolveApiUrl(evidenceManifest.bundle_url)}
                      download
                      className="px-4 py-2 rounded-lg bg-lime text-black font-mono text-xs font-bold flex items-center space-x-1.5"
                    >
                      <Package className="w-4 h-4" />
                      <span>Download Complete research_evidence_bundle.zip</span>
                    </a>
                  )}
                </div>

                {!evidenceManifest?.available ? (
                  <p className="text-xs font-mono text-muted">
                    EXPERIMENT UNAVAILABLE — NO VERIFIED RESULT. Run `python scripts/generate_benchmarks.py` to generate the Research Evidence Centre artifacts.
                  </p>
                ) : (
                  <div className="space-y-5">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs font-mono">
                      {(evidenceManifest.files || []).map((f: any) => (
                        <a
                          key={f.name}
                          href={resolveApiUrl(f.download_url)}
                          download
                          className="p-3 rounded bg-surface-2 border border-border hover:border-lime flex items-center justify-between"
                        >
                          <div>
                            <div className="text-text font-bold">{f.name}</div>
                            <div className="text-[10px] text-muted">SHA-256: {f.sha256.slice(0, 16)}… · {(f.size_bytes / 1024).toFixed(1)} KB</div>
                          </div>
                          <Download className="w-4 h-4 text-lime shrink-0" />
                        </a>
                      ))}
                    </div>

                    {evidenceManifest.figures?.length > 0 && (
                      <div className="space-y-3">
                        <h3 className="text-xs font-mono uppercase text-lime">
                          Auto-Generated Paper Figures ({evidenceManifest.figures.length})
                        </h3>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                          {evidenceManifest.figures.map((fig: any) => (
                            <div key={fig.name} className="p-3 rounded bg-surface-2 border border-border space-y-2">
                              <div className="text-[11px] font-mono text-text flex items-center justify-between">
                                <span className="truncate">{fig.name}</span>
                                <a href={resolveApiUrl(fig.url)} download className="text-lime underline ml-2">PNG</a>
                              </div>
                              <img src={resolveApiUrl(fig.url)} alt={fig.name} className="w-full rounded border border-border" />
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 10. EXPERIMENT HISTORY */}
          {activeSection === "experiment_history" && (
            <div className="glass-card p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-xl font-bold">10. Persisted Experiment History</h2>
                <button
                  onClick={refreshHistory}
                  className="px-3 py-1.5 rounded bg-surface-2 border border-border text-xs font-mono hover:border-lime"
                >
                  Refresh
                </button>
              </div>

              {historyList.length === 0 ? (
                <p className="text-xs font-mono text-muted">No research sessions persisted yet.</p>
              ) : (
                <div className="space-y-2">
                  {historyList.map((s) => (
                    <div
                      key={s.session_id}
                      className="p-4 rounded-lg bg-surface-2 border border-border flex flex-wrap items-center justify-between gap-3 text-xs font-mono"
                    >
                      <div>
                        <div className="text-text font-bold">
                          {s.dataset?.name || "Dataset"} · <span className="text-lime">{s.session_id}</span>
                        </div>
                        <div className="text-muted text-[11px]">
                          Status: {s.status} · Seed: {s.dataset?.random_seed} · Created: {s.created_iso}
                        </div>
                      </div>
                      <button
                        onClick={() => handleLoadSession(s.session_id)}
                        className="px-3 py-1.5 rounded bg-lime/15 border border-lime/40 text-lime font-bold hover:bg-lime/25"
                      >
                        Load into Dashboard
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
