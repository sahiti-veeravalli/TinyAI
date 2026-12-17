/**
 * TinyAI Client API.
 * Connects strictly to FastAPI backend; never fabricates synthetic fallback results.
 */

export const EXPERIMENT_UNAVAILABLE_MSG = "EXPERIMENT UNAVAILABLE — NO VERIFIED RESULT";
export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export function resolveApiUrl(path: string) {
  if (!path) return API_BASE;
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path.startsWith("/") ? "" : "/"}${path}`;
}

export async function fetchBenchmarks() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/benchmarks`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Backend benchmarks unavailable, using verified local data");
  }
  return null;
}

export async function fetchAblation() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/ablation`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Backend ablation unavailable, using verified local data");
  }
  return null;
}

export async function profileDataset(datasetName: string, costAsymmetry: number = 50.0) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/datasets/profile`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_name: datasetName, cost_asymmetry: costAsymmetry }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Profile API unavailable");
  }
  return null;
}

export async function recommendSchedule(profile: any) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/schedule/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Scheduler API unavailable");
  }
  return null;
}

export async function searchParetoPoints(datasetName: string, costAsymmetry: number = 50.0) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/schedule/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_name: datasetName, cost_asymmetry: costAsymmetry, n_trials: 16 }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Pareto search unavailable");
  }
  return null;
}

export async function dualPredict(datasetName: string, features: number[]) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_name: datasetName, features }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Dual predict unavailable");
  }
  return null;
}

export async function explainModel(datasetName: string) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_name: datasetName, n_features: 8 }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Explain API unavailable");
  }
  return null;
}

export async function simulateEdge(deviceId: string, modelSizeKb: number, latencyMeanMs: number) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/edge/simulate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_id: deviceId, model_size_kb: modelSizeKb, latency_mean_ms: latencyMeanMs }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Edge simulate unavailable");
  }
  return null;
}

export async function simulateDrift(datasetName: string, driftLevel: number = 0.35) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/monitor/simulate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_name: datasetName, drift_level: driftLevel }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Drift API unavailable");
  }
  return null;
}

export async function chatAssistant(messages: { role: string; content: string }[], datasetName: string = "credit_card_fraud") {
  try {
    const res = await fetch(`${API_BASE}/api/v1/assistant/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, dataset_name: datasetName }),
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Chat API unavailable");
  }
  return {
    reply: EXPERIMENT_UNAVAILABLE_MSG,
    citations: [],
  };
}

export async function generateReport(datasetName: string) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/report/generate?dataset_name=${datasetName}`, {
      method: "POST",
    });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Report API unavailable");
  }
  return null;
}

export async function fetchFleetTelemetry() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/fleet/status`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Fleet API unavailable");
  }
  return null;
}

export async function fetchModelRegistry() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/models/registry`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Model registry API unavailable");
  }
  return [];
}

export async function generateApiKey() {
  const res = await fetch(`${API_BASE}/api/v1/keys/generate`, { method: "POST" });
  if (!res.ok) {
    throw new Error(EXPERIMENT_UNAVAILABLE_MSG);
  }
  return await res.json();
}

export async function uploadDataset(file: File) {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/api/v1/datasets/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    throw new Error(err.detail || "Failed to upload and profile dataset");
  }
  return await res.json();
}

export async function runCompressionJob(datasetName: string, costAsymmetry: number = 50.0) {
  const res = await fetch(`${API_BASE}/api/v1/jobs/compress`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_name: datasetName, cost_asymmetry: costAsymmetry }),
  });
  if (!res.ok) {
    throw new Error("Failed to run compression job");
  }
  return await res.json();
}

export function getExportCppUrl(modelId: string) {
  return `${API_BASE}/api/v1/models/${encodeURIComponent(modelId)}/export/cpp`;
}

export function getExportPythonUrl(modelId: string) {
  return `${API_BASE}/api/v1/models/${encodeURIComponent(modelId)}/export/python`;
}

export function getModelDownloadUrl(modelId: string) {
  return `${API_BASE}/api/v1/models/${encodeURIComponent(modelId)}/download`;
}


export async function trainBaselineModel(payload: {
  dataset_id: string;
  model_type?: string;
  hyperparameters?: Record<string, any>;
  random_seed?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/models/train-baseline`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset_id: payload.dataset_id,
      model_type: payload.model_type || "mlp_resnet",
      hyperparameters: payload.hyperparameters || {},
      random_seed: payload.random_seed || 42,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Baseline training failed" }));
    throw new Error(err.detail || "Failed to train baseline model");
  }
  return await res.json();
}

export async function prepareDataset(payload: {
  dataset_id: string;
  target_column?: string;
  task_type?: string;
  test_size?: number;
  val_size?: number;
  random_seed?: number;
  cost_asymmetry?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/datasets/prepare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Preparation failed" }));
    throw new Error(err.detail || "Failed to prepare dataset splits");
  }
  return await res.json();
}

export async function runOptimization(payload: {
  dataset_id: string;
  baseline_model_id?: string;
  model_type?: string;
  pipeline_order?: string[];
  pruning_ratio?: number;
  pruning_type?: string;
  distillation_temperature?: number;
  distillation_alpha?: number;
  quantization_bits?: number;
  epochs?: number;
  tolerance_pct?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/optimize/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset_id: payload.dataset_id,
      baseline_model_id: payload.baseline_model_id,
      model_type: payload.model_type || "mlp_resnet",
      pipeline_order: payload.pipeline_order || ["distillation", "pruning", "quantization"],
      pruning_ratio: payload.pruning_ratio !== undefined ? payload.pruning_ratio : 0.35,
      pruning_type: payload.pruning_type || "unstructured_magnitude",
      distillation_temperature: payload.distillation_temperature !== undefined ? payload.distillation_temperature : 3.5,
      distillation_alpha: payload.distillation_alpha !== undefined ? payload.distillation_alpha : 0.75,
      quantization_bits: payload.quantization_bits !== undefined ? payload.quantization_bits : 8,
      epochs: payload.epochs !== undefined ? payload.epochs : 8,
      tolerance_pct: payload.tolerance_pct !== undefined ? payload.tolerance_pct : 2.0,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Optimization job failed" }));
    throw new Error(err.detail || "Failed to execute model optimization");
  }
  return await res.json();
}

export async function fetchExperiments() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/experiments`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Experiments API fallback");
  }
  return [];
}

export async function fetchExperimentDetails(experimentId: string) {
  const res = await fetch(`${API_BASE}/api/v1/experiments/${encodeURIComponent(experimentId)}`, { cache: "no-store" });
  if (!res.ok) throw new Error("Experiment not found");
  return await res.json();
}

export async function executeInference(modelId: string, features: any, isClassification: boolean = true) {
  const res = await fetch(`${API_BASE}/api/v1/inference/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: modelId,
      features,
      is_classification: isClassification,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Inference failed" }));
    throw new Error(err.detail || "Failed to execute inference");
  }
  return await res.json();
}

export async function promoteModel(modelId: string, status: string = "PRODUCTION") {
  const res = await fetch(`${API_BASE}/api/v1/models/${encodeURIComponent(modelId)}/promote`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId, status }),
  });
  if (!res.ok) throw new Error("Failed to promote model");
  return await res.json();
}

export function getPackageDownloadUrl(packageName: string) {
  const safeName = packageName.endsWith(".zip") ? packageName : `${packageName}.zip`;
  return `${API_BASE}/api/v1/packages/${encodeURIComponent(safeName)}/download`;
}


// --- Frozen Paper Research Workflow APIs ---

export async function researchInitDataset(payload: {
  dataset_id: string;
  source_type?: "benchmark" | "uploaded";
  target_column?: string;
  n_samples?: number;
  random_seed?: number;
  test_size?: number;
  val_size?: number;
  cost_fn?: number;
  cost_fp?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/dataset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Dataset initialization failed" }));
    throw new Error(err.detail || "Dataset initialization failed");
  }
  return await res.json();
}

export async function researchTrainModels(payload: {
  session_id: string;
  teacher_type?: "lightgbm" | "xgboost";
  n_estimators?: number;
  max_depth?: number;
  student_hidden_dims?: number[];
  temperature?: number;
  distillation_weight?: number;
  student_epochs?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Training failed" }));
    throw new Error(err.detail || "Training failed");
  }
  return await res.json();
}

export async function researchRunCompression(payload: {
  session_id: string;
  stage_order: string[];
  pruning_type: "structured_neurons" | "unstructured_magnitude";
  pruning_ratio: number;
  quantization_mode: "dynamic" | "static" | "none";
  temperature: number;
  distillation_weight: number;
  stage_epochs?: number;
  fine_tune_epochs?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/compress`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Compression failed" }));
    throw new Error(err.detail || "Compression failed");
  }
  return await res.json();
}

export async function researchRunStageOrders(payload: {
  session_id: string;
  pruning_ratio: number;
  quantization_mode: "dynamic" | "static";
  temperature: number;
  distillation_weight: number;
  stage_epochs?: number;
  fine_tune_epochs?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/stage-orders`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Stage-order sweep failed" }));
    throw new Error(err.detail || "Stage-order sweep failed");
  }
  return await res.json();
}

export async function researchRunScheduler(payload: {
  session_id: string;
  cost_fp: number;
  cost_fn: number;
  b_max_kb: number;
  t_max_ms: number;
  m_max_mb: number;
  epsilon_risk: number;
  compact_grid?: boolean;
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/scheduler`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Scheduler failed" }));
    throw new Error(err.detail || "Scheduler failed");
  }
  return await res.json();
}

export async function researchRunBaselines(payload: {
  session_id: string;
  b_max_kb: number;
  t_max_ms: number;
  m_max_mb: number;
  epsilon_risk: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/baselines`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Baseline comparison failed" }));
    throw new Error(err.detail || "Baseline comparison failed");
  }
  return await res.json();
}

export async function researchFetchMultiseedResults() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/research/multiseed-results`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Multi-seed results unavailable");
  }
  return { available: false };
}

export async function researchRunBenchmark(payload: {
  session_id: string;
  artifact_key?: "selected" | "compressed";
  n_warmup?: number;
  n_iterations?: number;
  sample_features?: number[];
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/benchmark`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Benchmark failed" }));
    throw new Error(err.detail || "Benchmark failed");
  }
  return await res.json();
}

export async function researchUploadRpiMeasurement(payload: {
  session_id: string;
  device_model: string;
  os_image: string;
  cpu_governor?: string;
  onnxruntime_version: string;
  median_ms: number;
  p95_ms: number;
  peak_rss_mb: number;
  model_size_bytes: number;
  n_iterations?: number;
}) {
  const res = await fetch(`${API_BASE}/api/v1/research/benchmark/rpi-upload`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Failed to save Raspberry Pi measurement" }));
    throw new Error(err.detail || "Failed to save Raspberry Pi measurement");
  }
  return await res.json();
}

export async function researchFetchHistory() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/research/history`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Research history unavailable");
  }
  return { count: 0, sessions: [] };
}

export async function researchFetchSession(sessionId: string) {
  const res = await fetch(`${API_BASE}/api/v1/research/session/${encodeURIComponent(sessionId)}`, {
    cache: "no-store",
  });
  if (!res.ok) throw new Error("Research session not found");
  return await res.json();
}

export function getRpiScriptDownloadUrl(nFeatures: number = 30) {
  return `${API_BASE}/api/v1/research/benchmark/rpi-script?n_features=${nFeatures}`;
}


export async function researchFetchEvidenceManifest() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/research/evidence/manifest`, { cache: "no-store" });
    if (res.ok) return await res.json();
  } catch (e) {
    console.warn("Evidence manifest unavailable");
  }
  return { available: false, files: [], figures: [], bundle_available: false };
}
