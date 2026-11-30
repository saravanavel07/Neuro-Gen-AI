import React, { useEffect, useMemo, useState } from "react";
import {
  PageName,
  WorkspaceState,
} from "../types";
import {
  BarComparisonChart,
  ConfusionMatrixHeatmap,
  KnowledgeGraphSvg,
  LossCurveChart,
} from "./Visuals";

export async function bridgeCall<T = any>(action: string, payload: Record<string, unknown> = {}): Promise<T> {
  const resp = await fetch(`/api/bridge/${action}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data as T;
}

const PageHeader: React.FC<{ kicker: string; title: string; description: string }> = ({
  kicker,
  title,
  description,
}) => (
  <div className="mb-6 border-b border-[#26362D] pb-4">
    <div className="font-mono text-xs text-[#38A66A]">{kicker}</div>
    <h1 className="mt-1 text-2xl font-medium text-white">{title}</h1>
    <p className="mt-1 text-sm text-[#A5B0A9]">{description}</p>
  </div>
);

const MetricBox: React.FC<{ label: string; value: string | number; sub?: string }> = ({
  label,
  value,
  sub,
}) => (
  <div className="ng-surface-interactive p-4">
    <div className="text-xs text-[#A5B0A9]">{label}</div>
    <div className="mt-1 font-mono text-2xl font-medium text-white tabular-nums">{value}</div>
    {sub && <div className="mt-1 text-xs text-[#8DB99B]">{sub}</div>}
  </div>
);

const PRIMARY_BTN =
  "rounded-md border border-[#38A66A] bg-[#123D2B] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#19533B] disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer";
const SECONDARY_BTN =
  "rounded-md border border-[#26362D] bg-[#121815] px-4 py-2 text-xs font-medium text-[#E6ECE8] transition-colors hover:border-[#38A66A] whitespace-nowrap shrink-0 cursor-pointer";
const INPUT_CLS =
  "w-full rounded-md border border-[#26362D] bg-[#0B0F0D] px-3 py-2 text-sm text-white focus:border-[#38A66A] focus:outline-none";

// 2. Intelligence Dashboard
export const DashboardPage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state }) => {
  const { summary, models, experiments, predictions } = state;
  const latestModel = models[0];
  const lossHistory = latestModel ? JSON.parse(latestModel.loss_history_json || "[]") : [];

  const distCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    predictions.forEach((p) => {
      counts[p.hybrid_prediction] = (counts[p.hybrid_prediction] || 0) + 1;
    });
    return Object.entries(counts).map(([label, primary]) => ({ label, primary }));
  }, [predictions]);

  const expBars = experiments.slice(0, 6).map((e) => ({
    label: e.name,
    primary: Math.round((e.hybrid_accuracy ?? e.neural_accuracy ?? 0) * 100),
    secondary: Math.round((e.neural_accuracy ?? 0) * 100),
  }));

  return (
    <div>
      <PageHeader
        kicker="Telemetry & Observability"
        title="Intelligence Dashboard"
        description="Live metrics aggregated directly from SQLite models, symbolic rule evaluations, and hybrid experiments."
      />

      <div className="mb-6 grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-6">
        <MetricBox label="Total Experiments" value={summary.total_experiments} sub="Stored in SQLite" />
        <MetricBox
          label="Best Neural Acc"
          value={summary.best_neural_accuracy !== null ? `${(summary.best_neural_accuracy * 100).toFixed(1)}%` : "N/A"}
          sub="Validated split"
        />
        <MetricBox label="Symbolic Execs" value={predictions.length} sub={`${summary.active_rules} active rules`} />
        <MetricBox label="Hybrid Decisions" value={summary.hybrid_decisions} sub="Audited traces" />
        <MetricBox label="Active Models" value={summary.active_models} sub="Saved artifacts" />
        <MetricBox label="Datasets" value={summary.available_datasets} sub="Ready in registry" />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <LossCurveChart
          lossHistory={lossHistory}
          title={latestModel ? `Neural Loss Curve · ${latestModel.name}` : "Neural Training Loss"}
        />
        <BarComparisonChart
          items={expBars.length ? expBars : [{ label: "No experiments yet", primary: 0, secondary: 0 }]}
          title="Hybrid vs Neural Accuracy (%)"
          primaryLabel="Hybrid"
          secondaryLabel="Neural"
          unit="%"
        />
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 lg:grid-cols-2">
        <BarComparisonChart
          items={distCounts.length ? distCounts : [{ label: "No predictions", primary: 0 }]}
          title="Hybrid Decision Distribution"
          primaryLabel="Predictions"
        />
        <div className="ng-surface p-4">
          <div className="mb-3 text-xs font-medium text-white">Recent Experiments</div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#26362D] text-[#A5B0A9]">
                <tr>
                  <th className="py-2 pr-3">Experiment</th>
                  <th className="py-2 pr-3">Policy</th>
                  <th className="py-2 pr-3 font-mono">Neural</th>
                  <th className="py-2 font-mono">Hybrid</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1B2821]">
                {experiments.slice(0, 6).map((e) => (
                  <tr key={e.id}>
                    <td className="py-2 pr-3 text-white">{e.name}</td>
                    <td className="py-2 pr-3 font-mono text-[#A5B0A9]">{e.decision_policy}</td>
                    <td className="py-2 pr-3 font-mono text-[#8DB99B] tabular-nums">
                      {e.neural_accuracy !== null ? `${(e.neural_accuracy * 100).toFixed(1)}%` : "—"}
                    </td>
                    <td className="py-2 font-mono text-[#38A66A] tabular-nums">
                      {e.hybrid_accuracy !== null ? `${(e.hybrid_accuracy * 100).toFixed(1)}%` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};

// 3. Neural Engine
export const NeuralEnginePage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state, onRefresh }) => {
  const [datasetName, setDatasetName] = useState(state.datasets[0]?.name || "sample_data.csv");
  const [modelName, setModelName] = useState("neurogen_custom_mlp");
  const [epochs, setEpochs] = useState(30);
  const [lr, setLr] = useState(0.03);
  const [testSize, setTestSize] = useState(0.2);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [trainResult, setTrainResult] = useState<any>(null);

  const [predModel, setPredModel] = useState(state.models[0]?.name || "");
  const [predInput, setPredInput] = useState({
    transaction_amount: 65000,
    location_mismatch: "true",
    unusual_activity: "true",
    velocity_score: 0.86,
    account_age_days: 22,
    device_trust_score: 0.25,
    channel: "wire_desk",
    merchant_category: "crypto_exchange",
    prior_alerts: 3,
  });
  const [predResult, setPredResult] = useState<any>(null);

  useEffect(() => {
    if (!predModel && state.models[0]?.name) {
      setPredModel(state.models[0].name);
    }
  }, [state.models, predModel]);

  const handleTrain = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await bridgeCall("train_neural", {
        dataset_name: datasetName,
        model_name: modelName,
        epochs,
        learning_rate: lr,
        test_size: testSize,
      });
      setTrainResult(res);
      setPredModel(res.model_name);
      await onRefresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handlePredict = async () => {
    setError(null);
    try {
      const res = await bridgeCall("neural_predict", {
        model_name: predModel,
        features: predInput,
      });
      setPredResult(res);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <div>
      <PageHeader
        kicker="Deep Tabular Learning"
        title="Neural Engine"
        description="Train multi-layer tabular neural networks on registered CSV datasets, inspect metrics, and execute predictions."
      />
      {error && <div className="mb-4 rounded border border-[#D96B6B]/50 bg-[#D96B6B]/10 p-3 text-xs text-[#F09C9C]">{error}</div>}

      <div className="mb-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="ng-surface space-y-4 p-5">
          <div className="text-sm font-medium text-white">Train Neural Model</div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">Dataset</label>
              <select className={INPUT_CLS} value={datasetName} onChange={(e) => setDatasetName(e.target.value)}>
                {state.datasets.map((d) => (
                  <option key={d.id} value={d.name}>
                    {d.name} ({d.row_count} rows)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">Model Name</label>
              <input className={INPUT_CLS} value={modelName} onChange={(e) => setModelName(e.target.value)} />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">Epochs ({epochs})</label>
              <input type="range" min={10} max={60} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="w-full accent-[#38A66A]" />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">Learning Rate</label>
              <select className={INPUT_CLS} value={lr} onChange={(e) => setLr(Number(e.target.value))}>
                <option value={0.01}>0.01</option>
                <option value={0.02}>0.02</option>
                <option value={0.03}>0.03</option>
                <option value={0.05}>0.05</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">Test Split ({Math.round(testSize * 100)}%)</label>
              <input type="range" min={0.1} max={0.4} step={0.05} value={testSize} onChange={(e) => setTestSize(Number(e.target.value))} className="w-full accent-[#38A66A]" />
            </div>
          </div>
          {busy && <div className="ng-pulse-line" />}
          <button onClick={handleTrain} disabled={busy} className={PRIMARY_BTN}>
            {busy ? "Training Neural Network..." : "Train & Save Model"}
          </button>
        </div>

        <div className="ng-surface space-y-4 p-5">
          <div className="text-sm font-medium text-white">Single-Record Inference</div>
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">Saved Model</label>
            <select className={INPUT_CLS} value={predModel} onChange={(e) => setPredModel(e.target.value)}>
              {state.models.map((m) => (
                <option key={m.id} value={m.name}>
                  {m.name} · Acc {(m.accuracy * 100).toFixed(1)}%
                </option>
              ))}
            </select>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">transaction_amount</label>
              <input
                type="number"
                className={INPUT_CLS}
                value={predInput.transaction_amount}
                onChange={(e) => setPredInput({ ...predInput, transaction_amount: Number(e.target.value) })}
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">velocity_score</label>
              <input
                type="number"
                step="0.05"
                className={INPUT_CLS}
                value={predInput.velocity_score}
                onChange={(e) => setPredInput({ ...predInput, velocity_score: Number(e.target.value) })}
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">device_trust_score</label>
              <input
                type="number"
                step="0.05"
                className={INPUT_CLS}
                value={predInput.device_trust_score}
                onChange={(e) => setPredInput({ ...predInput, device_trust_score: Number(e.target.value) })}
              />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">location_mismatch</label>
              <select className={INPUT_CLS} value={predInput.location_mismatch} onChange={(e) => setPredInput({ ...predInput, location_mismatch: e.target.value })}>
                <option value="true">true</option>
                <option value="false">false</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">unusual_activity</label>
              <select className={INPUT_CLS} value={predInput.unusual_activity} onChange={(e) => setPredInput({ ...predInput, unusual_activity: e.target.value })}>
                <option value="true">true</option>
                <option value="false">false</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">account_age_days</label>
              <input
                type="number"
                className={INPUT_CLS}
                value={predInput.account_age_days}
                onChange={(e) => setPredInput({ ...predInput, account_age_days: Number(e.target.value) })}
              />
            </div>
          </div>
          <button onClick={handlePredict} className={PRIMARY_BTN}>
            Run Prediction
          </button>
          {predResult && (
            <div className="rounded border border-[#26362D] bg-[#0B0F0D] p-3 text-xs">
              <div className="flex items-center justify-between">
                <span className="text-[#A5B0A9]">Predicted Class: <strong className="font-mono text-[#38A66A]">{predResult.predicted_label}</strong></span>
                <span className="font-mono text-white">Conf {(predResult.confidence * 100).toFixed(1)}% · {predResult.inference_time_ms} ms</span>
              </div>
              <pre className="mt-2 overflow-x-auto text-[#8DB99B]">{JSON.stringify(predResult.probabilities, null, 2)}</pre>
            </div>
          )}
        </div>
      </div>

      {trainResult && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
            <MetricBox label="Accuracy" value={`${(trainResult.accuracy * 100).toFixed(1)}%`} />
            <MetricBox label="Precision" value={`${(trainResult.precision * 100).toFixed(1)}%`} />
            <MetricBox label="Recall" value={`${(trainResult.recall * 100).toFixed(1)}%`} />
            <MetricBox label="F1 Score" value={`${(trainResult.f1 * 100).toFixed(1)}%`} />
            <MetricBox label="ROC-AUC" value={trainResult.roc_auc ?? "N/A"} sub={`${trainResult.inference_time_ms} ms/sample`} />
          </div>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <LossCurveChart lossHistory={trainResult.loss_history} title={`Training Curve · ${trainResult.model_name}`} />
            <ConfusionMatrixHeatmap matrix={trainResult.confusion_matrix} labels={trainResult.class_labels} />
          </div>
        </div>
      )}
    </div>
  );
};

// 4. Symbolic Reasoning Engine
export const SymbolicEnginePage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state, onRefresh }) => {
  const [facts, setFacts] = useState({
    transaction_amount: 65000,
    location_mismatch: "true",
    unusual_activity: "true",
    velocity_score: 0.84,
    account_age_days: 30,
    device_trust_score: 0.32,
    prior_alerts: 2,
  });
  const [targetKey, setTargetKey] = useState("risk_level");
  const [inferRes, setInferRes] = useState<any>(null);
  const [ruleName, setRuleName] = useState("");
  const [ruleText, setRuleText] = useState(
    "IF transaction_amount > 50000 AND location_mismatch = true AND unusual_activity = true THEN risk_level = HIGH"
  );
  const [rulePrio, setRulePrio] = useState(85);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const runInference = async () => {
    setErr(null);
    try {
      const res = await bridgeCall("symbolic_infer", { facts, target_key: targetKey });
      setInferRes(res);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  const handleCreateRule = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    try {
      await bridgeCall("rule_create", {
        name: ruleName || "Custom Domain Rule",
        rule_text: ruleText,
        priority: rulePrio,
        enabled: true,
      });
      setRuleName("");
      setMsg("Symbolic rule saved to SQLite.");
      await onRefresh();
    } catch (ex) {
      setErr((ex as Error).message);
    }
  };

  const handleDeleteRule = async (id: number) => {
    await bridgeCall("rule_delete", { id });
    await onRefresh();
  };

  return (
    <div>
      <PageHeader
        kicker="Deterministic Logic & Forward Chaining"
        title="Symbolic Reasoning Engine"
        description="Execute prioritized IF-THEN rules, inspect matched clauses and conflicts, and manage persistent logic rules."
      />
      {err && <div className="mb-4 rounded border border-[#D96B6B]/50 bg-[#D96B6B]/10 p-3 text-xs text-[#F09C9C]">{err}</div>}
      {msg && <div className="mb-4 rounded border border-[#38A66A]/50 bg-[#123D2B]/40 p-3 text-xs text-[#8DB99B]">{msg}</div>}

      <div className="mb-6 grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="ng-surface space-y-4 p-5">
          <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-white">Input Logical Facts</span>
            <button
              type="button"
              onClick={() =>
                setFacts({
                  transaction_amount: 1200,
                  location_mismatch: "false",
                  unusual_activity: "false",
                  velocity_score: 0.14,
                  account_age_days: 820,
                  device_trust_score: 0.94,
                  prior_alerts: 0,
                })
              }
              className="text-xs text-[#8DB99B] underline cursor-pointer"
            >
              Load Trusted Preset
            </button>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">transaction_amount</label>
              <input type="number" className={INPUT_CLS} value={facts.transaction_amount} onChange={(e) => setFacts({ ...facts, transaction_amount: Number(e.target.value) })} />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">velocity_score</label>
              <input type="number" step="0.05" className={INPUT_CLS} value={facts.velocity_score} onChange={(e) => setFacts({ ...facts, velocity_score: Number(e.target.value) })} />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">location_mismatch</label>
              <select className={INPUT_CLS} value={facts.location_mismatch} onChange={(e) => setFacts({ ...facts, location_mismatch: e.target.value })}>
                <option value="true">true</option>
                <option value="false">false</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">unusual_activity</label>
              <select className={INPUT_CLS} value={facts.unusual_activity} onChange={(e) => setFacts({ ...facts, unusual_activity: e.target.value })}>
                <option value="true">true</option>
                <option value="false">false</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">account_age_days</label>
              <input type="number" className={INPUT_CLS} value={facts.account_age_days} onChange={(e) => setFacts({ ...facts, account_age_days: Number(e.target.value) })} />
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#A5B0A9]">device_trust_score</label>
              <input type="number" step="0.05" className={INPUT_CLS} value={facts.device_trust_score} onChange={(e) => setFacts({ ...facts, device_trust_score: Number(e.target.value) })} />
            </div>
          </div>
          <div className="flex items-end gap-3">
            <div className="flex-1">
              <label className="mb-1 block text-xs text-[#A5B0A9]">Target Key</label>
              <input className={INPUT_CLS} value={targetKey} onChange={(e) => setTargetKey(e.target.value)} />
            </div>
            <button onClick={runInference} className={PRIMARY_BTN}>
              Execute Inference
            </button>
          </div>
        </div>

        <div className="ng-surface space-y-3 p-5">
          <div className="text-sm font-medium text-white">Inference Result & Reasoning Trace</div>
          {!inferRes ? (
            <p className="text-sm text-[#A5B0A9]">Configure facts on the left and click Execute Inference.</p>
          ) : (
            <div className="space-y-3">
              <div className="grid grid-cols-3 gap-3">
                <MetricBox label="Conclusion" value={inferRes.primary_conclusion_value} sub={inferRes.primary_conclusion_key} />
                <MetricBox label="Matched Rules" value={inferRes.matched_rules.length} />
                <MetricBox label="Conflicts" value={inferRes.conflicts.length} />
              </div>
              <p className="text-xs text-[#E6ECE8]">{inferRes.explanation}</p>
              {inferRes.matched_rules.map((mr: any) => (
                <div key={mr.rule_id} className="rounded border border-[#26362D] bg-[#0B0F0D] p-3 text-xs">
                  <div className="font-medium text-[#8DB99B]">
                    [P{mr.priority}] {mr.rule_name} → {mr.conclusion_key} = {mr.conclusion_value}
                  </div>
                  <div className="mt-1 font-mono text-[#A5B0A9]">{mr.sympy_form}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <form onSubmit={handleCreateRule} className="ng-surface space-y-3 p-5">
          <div className="text-sm font-medium text-white">Create IF-THEN Rule</div>
          <input className={INPUT_CLS} placeholder="Rule Name" value={ruleName} onChange={(e) => setRuleName(e.target.value)} required />
          <textarea className={`${INPUT_CLS} font-mono text-xs`} rows={3} value={ruleText} onChange={(e) => setRuleText(e.target.value)} />
          <div className="flex items-center justify-between gap-4">
            <label className="text-xs text-[#A5B0A9]">Priority: {rulePrio}</label>
            <input type="range" min={1} max={100} value={rulePrio} onChange={(e) => setRulePrio(Number(e.target.value))} className="flex-1 accent-[#38A66A]" />
            <button type="submit" className={PRIMARY_BTN}>
              Add Rule
            </button>
          </div>
        </form>

        <div className="ng-surface p-5">
          <div className="mb-3 text-sm font-medium text-white">Active Rules ({state.rules.length})</div>
          <div className="max-h-64 space-y-2 overflow-y-auto pr-1">
            {state.rules.map((r) => (
              <div key={r.id} className="flex items-start justify-between gap-3 rounded border border-[#26362D] bg-[#0B0F0D] p-3 text-xs">
                <div>
                  <div className="font-medium text-white">
                    {r.name} <span className="font-mono text-[#8DB99B]">· P{r.priority}</span>
                  </div>
                  <div className="mt-1 font-mono text-[#A5B0A9]">{r.rule_text}</div>
                </div>
                <button onClick={() => handleDeleteRule(r.id)} className="text-xs text-[#D96B6B] hover:underline cursor-pointer">
                  Delete
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

// 5. Hybrid Intelligence Engine
export const HybridEnginePage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state, onRefresh }) => {
  const [modelName, setModelName] = useState(state.models[0]?.name || "");
  const [policy, setPolicy] = useState("confidence_weighted");
  const [threshold, setThreshold] = useState(0.72);
  const [features, setFeatures] = useState({
    transaction_amount: 72500,
    location_mismatch: "true",
    unusual_activity: "true",
    velocity_score: 0.88,
    account_age_days: 22,
    device_trust_score: 0.28,
    channel: "wire_desk",
    merchant_category: "crypto_exchange",
    prior_alerts: 3,
  });
  const [result, setResult] = useState<any>(null);
  const [busy, setBusy] = useState(false);

  const runHybrid = async () => {
    setBusy(true);
    try {
      const res = await bridgeCall("hybrid_analyze", {
        model_name: modelName || undefined,
        features,
        policy,
        confidence_threshold: threshold,
      });
      setResult(res);
      await onRefresh();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        kicker="Central Neuro-Symbolic Pipeline"
        title="Hybrid Intelligence Engine"
        description="Couples neural probability predictions with forward-chaining symbolic rules and explicit conflict resolution."
      />

      <div className="ng-surface mb-6 flex flex-wrap items-center gap-2 p-3 font-mono text-xs text-[#8DB99B]">
        <span>Input Data</span>
        <span className="text-[#38A66A]">→</span>
        <span>Preprocessing</span>
        <span className="text-[#38A66A]">→</span>
        <span>Neural Prediction</span>
        <span className="text-[#38A66A]">→</span>
        <span>Symbolic Rules</span>
        <span className="text-[#38A66A]">→</span>
        <span>Conflict Resolution</span>
        <span className="text-[#38A66A]">→</span>
        <span className="text-white">Hybrid Decision</span>
      </div>

      <div className="ng-surface mb-6 space-y-4 p-5">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">Neural Model</label>
            <select className={INPUT_CLS} value={modelName} onChange={(e) => setModelName(e.target.value)}>
              {state.models.map((m) => (
                <option key={m.id} value={m.name}>{m.name}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">Decision Policy</label>
            <select className={INPUT_CLS} value={policy} onChange={(e) => setPolicy(e.target.value)}>
              <option value="confidence_weighted">confidence_weighted</option>
              <option value="symbolic_override">symbolic_override</option>
              <option value="neural_primary">neural_primary</option>
              <option value="consensus_strict">consensus_strict</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">Confidence Threshold ({threshold.toFixed(2)})</label>
            <input type="range" min={0.5} max={0.95} step={0.02} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} className="mt-2 w-full accent-[#38A66A]" />
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">transaction_amount</label>
            <input type="number" className={INPUT_CLS} value={features.transaction_amount} onChange={(e) => setFeatures({ ...features, transaction_amount: Number(e.target.value) })} />
          </div>
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">location_mismatch</label>
            <select className={INPUT_CLS} value={features.location_mismatch} onChange={(e) => setFeatures({ ...features, location_mismatch: e.target.value })}>
              <option value="true">true</option>
              <option value="false">false</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">unusual_activity</label>
            <select className={INPUT_CLS} value={features.unusual_activity} onChange={(e) => setFeatures({ ...features, unusual_activity: e.target.value })}>
              <option value="true">true</option>
              <option value="false">false</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs text-[#A5B0A9]">velocity_score</label>
            <input type="number" step="0.05" className={INPUT_CLS} value={features.velocity_score} onChange={(e) => setFeatures({ ...features, velocity_score: Number(e.target.value) })} />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button onClick={runHybrid} disabled={busy} className={PRIMARY_BTN}>
            {busy ? "Analyzing..." : "Execute Hybrid Analysis"}
          </button>
          <button
            type="button"
            onClick={() =>
              setFeatures({
                transaction_amount: 54000,
                location_mismatch: "true",
                unusual_activity: "true",
                velocity_score: 0.32,
                account_age_days: 780,
                device_trust_score: 0.88,
                channel: "web_portal",
                merchant_category: "cloud_infra",
                prior_alerts: 0,
              })
            }
            className={SECONDARY_BTN}
          >
            Load Conflict Preset
          </button>
        </div>
      </div>

      {result && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="ng-surface p-4">
              <div className="text-xs text-[#A5B0A9]">A. Neural Prediction</div>
              <div className="mt-1 font-mono text-2xl text-white">{result.neural.predicted_label}</div>
              <div className="mt-1 text-xs text-[#8DB99B]">Confidence {(result.neural.confidence * 100).toFixed(1)}%</div>
              <pre className="mt-3 overflow-x-auto text-xs text-[#A5B0A9]">{JSON.stringify(result.neural.probabilities, null, 2)}</pre>
            </div>
            <div className="ng-surface p-4">
              <div className="text-xs text-[#A5B0A9]">B. Symbolic Reasoning</div>
              <div className="mt-1 font-mono text-2xl text-white">{result.symbolic.conclusion_value}</div>
              <div className="mt-1 text-xs text-[#8DB99B]">{result.symbolic.matched_rules.length} matched rule(s)</div>
              <div className="mt-3 space-y-1 text-xs text-[#E6ECE8]">
                {result.symbolic.matched_rules.map((mr: any) => (
                  <div key={mr.rule_id}>· {mr.rule_name} (P{mr.priority})</div>
                ))}
              </div>
            </div>
            <div className="ng-surface p-4">
              <div className="text-xs text-[#A5B0A9]">C. Combined Hybrid Decision</div>
              <div className="mt-1 font-mono text-2xl text-[#38A66A]">{result.hybrid.final_decision}</div>
              <div className="mt-1 text-xs text-[#8DB99B]">{result.hybrid.agreement_status} · {result.total_latency_ms} ms</div>
              <p className="mt-3 text-xs text-[#E6ECE8]">{result.hybrid.resolution_notes}</p>
            </div>
          </div>

          <div className="ng-surface p-4 text-xs">
            <div className="mb-1 font-medium text-white">Persisted Explanation (Prediction #{result.prediction_id})</div>
            <p className="text-[#A5B0A9]">{result.explanation_text}</p>
            {result.hybrid.contradictory_facts.length > 0 && (
              <div className="mt-2 rounded border border-[#D4A74F]/40 bg-[#D4A74F]/10 p-2 text-[#E7C983]">
                {result.hybrid.contradictory_facts.join(" | ")}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

// 6. Knowledge Graph
export const KnowledgeGraphPage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state, onRefresh }) => {
  const [search, setSearch] = useState("");
  const [layoutMode, setLayoutMode] = useState("layered");
  const [sourceNode, setSourceNode] = useState("TransactionEvent");
  const [targetNode, setTargetNode] = useState("RiskLevel_HIGH");
  const [newName, setNewName] = useState("");
  const [newType, setNewType] = useState("Entity");

  const filteredEntities = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return state.kg_entities;
    return state.kg_entities.filter(
      (e) => e.name.toLowerCase().includes(q) || e.entity_type.toLowerCase().includes(q)
    );
  }, [state.kg_entities, search]);

  const shortestPath = useMemo(() => {
    const adj = new Map<string, string[]>();
    state.kg_relationships.forEach((r) => {
      const list = adj.get(r.source_name) || [];
      list.push(r.target_name);
      adj.set(r.source_name, list);
    });
    const queue: string[][] = [[sourceNode]];
    const visited = new Set([sourceNode]);
    while (queue.length > 0) {
      const path = queue.shift()!;
      const curr = path[path.length - 1];
      if (curr === targetNode) return path;
      for (const nxt of adj.get(curr) || []) {
        if (!visited.has(nxt)) {
          visited.add(nxt);
          queue.push([...path, nxt]);
        }
      }
    }
    return [];
  }, [state.kg_relationships, sourceNode, targetNode]);

  const handleAddNode = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    await bridgeCall("kg_create_entity", { name: newName, entity_type: newType });
    setNewName("");
    await onRefresh();
  };

  return (
    <div>
      <PageHeader
        kicker="Structured Ontology"
        title="Knowledge Graph"
        description="Inspect entities, facts, rules, and directed reasoning paths connecting neural predictions to symbolic outcomes."
      />

      <div className="mb-4 grid grid-cols-1 gap-3 md:grid-cols-4">
        <input className={INPUT_CLS} placeholder="Search entities..." value={search} onChange={(e) => setSearch(e.target.value)} />
        <select className={INPUT_CLS} value={layoutMode} onChange={(e) => setLayoutMode(e.target.value)}>
          <option value="layered">Layered Inference Flow</option>
          <option value="circular">Circular Topology</option>
        </select>
        <select className={INPUT_CLS} value={sourceNode} onChange={(e) => setSourceNode(e.target.value)}>
          {state.kg_entities.map((e) => (
            <option key={e.id} value={e.name}>From: {e.name}</option>
          ))}
        </select>
        <select className={INPUT_CLS} value={targetNode} onChange={(e) => setTargetNode(e.target.value)}>
          {state.kg_entities.map((e) => (
            <option key={e.id} value={e.name}>To: {e.name}</option>
          ))}
        </select>
      </div>

      {shortestPath.length > 0 && (
        <div className="mb-4 rounded border border-[#38A66A]/40 bg-[#123D2B]/30 px-4 py-2 font-mono text-xs text-[#8DB99B]">
          Reasoning Path: {shortestPath.join(" → ")}
        </div>
      )}

      <KnowledgeGraphSvg
        entities={filteredEntities}
        relationships={state.kg_relationships}
        highlightedPath={shortestPath}
        layoutMode={layoutMode}
      />

      <form onSubmit={handleAddNode} className="ng-surface mt-4 flex flex-wrap items-center gap-3 p-4">
        <input className="flex-1 rounded-md border border-[#26362D] bg-[#0B0F0D] px-3 py-2 text-sm text-white" placeholder="New entity name..." value={newName} onChange={(e) => setNewName(e.target.value)} />
        <select className="rounded-md border border-[#26362D] bg-[#0B0F0D] px-3 py-2 text-sm text-white" value={newType} onChange={(e) => setNewType(e.target.value)}>
          {["Entity", "Fact", "Rule", "Model", "Inference", "Outcome"].map((t) => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>
        <button type="submit" className={PRIMARY_BTN}>Add Entity</button>
      </form>
    </div>
  );
};

// 7. Decision Explanation
export const ExplanationsPage: React.FC<{ state: WorkspaceState }> = ({ state }) => {
  const [selectedId, setSelectedId] = useState<number>(state.explanations[0]?.prediction_id ?? 0);
  const chosen = state.explanations.find((e) => e.prediction_id === selectedId) || state.explanations[0];

  return (
    <div>
      <PageHeader
        kicker="Audit Trail & Explainability"
        title="Decision Explanation"
        description="Inspect persisted hybrid decision trails linking raw inputs, neural confidence, matched rules, and contradictions."
      />
      {!chosen ? (
        <div className="ng-surface p-5 text-sm text-[#A5B0A9]">No explanations recorded yet. Run an analysis in the Hybrid Intelligence Engine.</div>
      ) : (
        <div className="space-y-4">
          <div className="ng-surface p-4">
            <label className="mb-2 block text-xs text-[#A5B0A9]">Select Audit Record</label>
            <select className={INPUT_CLS} value={chosen.prediction_id} onChange={(e) => setSelectedId(Number(e.target.value))}>
              {state.explanations.map((ex) => (
                <option key={ex.prediction_id} value={ex.prediction_id}>
                  #{ex.prediction_id} · Neural {ex.neural_prediction} ({(ex.model_confidence * 100).toFixed(0)}%) → Hybrid {ex.hybrid_decision}
                </option>
              ))}
            </select>
          </div>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <MetricBox label="Neural" value={chosen.neural_prediction} sub={`${(chosen.model_confidence * 100).toFixed(1)}% confidence`} />
            <MetricBox label="Symbolic" value={chosen.symbolic_prediction} />
            <MetricBox label="Hybrid Verdict" value={chosen.hybrid_decision} sub={chosen.decision_policy} />
            <MetricBox label="Latency" value={`${chosen.inference_time_ms.toFixed(2)} ms`} />
          </div>
          <div className="ng-surface p-4 text-sm text-[#E6ECE8]">
            <div className="mb-1 text-xs text-[#A5B0A9]">Explanation</div>
            {chosen.explanation_text}
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="ng-surface p-4">
              <div className="mb-2 text-xs font-medium text-white">Original Input</div>
              <pre className="overflow-x-auto text-xs text-[#8DB99B]">{JSON.stringify(JSON.parse(chosen.input_json), null, 2)}</pre>
            </div>
            <div className="ng-surface p-4">
              <div className="mb-2 text-xs font-medium text-white">Supporting & Contradictory Facts</div>
              <div className="space-y-1 text-xs text-[#A5B0A9]">
                {JSON.parse(chosen.supporting_facts_json).map((sf: string, i: number) => (
                  <div key={i} className="font-mono text-[#8DB99B]">+ {sf}</div>
                ))}
                {JSON.parse(chosen.contradictory_facts_json).map((cf: string, i: number) => (
                  <div key={i} className="mt-2 text-[#E7C983]">! {cf}</div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

// 8. Experiment Laboratory
export const ExperimentsPage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state, onRefresh }) => {
  const [name, setName] = useState("Neuro-Symbolic Benchmark Run");
  const [ds, setDs] = useState(state.datasets[0]?.name || "sample_data.csv");
  const [model, setModel] = useState(state.models[0]?.name || "");
  const [policy, setPolicy] = useState("confidence_weighted");
  const [busy, setBusy] = useState(false);
  const [lastExp, setLastExp] = useState<any>(null);

  const runExperiment = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const res = await bridgeCall("run_experiment", {
        name,
        dataset_name: ds,
        model_name: model || undefined,
        decision_policy: policy,
      });
      setLastExp(res);
      await onRefresh();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <PageHeader
        kicker="Research Workbench"
        title="Experiment Laboratory"
        description="Benchmark Neural vs Hybrid performance across full datasets and persist structured experiment records."
      />
      <form onSubmit={runExperiment} className="ng-surface mb-6 grid grid-cols-1 gap-4 p-5 md:grid-cols-4">
        <input className={INPUT_CLS} value={name} onChange={(e) => setName(e.target.value)} placeholder="Experiment Name" />
        <select className={INPUT_CLS} value={ds} onChange={(e) => setDs(e.target.value)}>
          {state.datasets.map((d) => <option key={d.id} value={d.name}>{d.name}</option>)}
        </select>
        <select className={INPUT_CLS} value={policy} onChange={(e) => setPolicy(e.target.value)}>
          <option value="confidence_weighted">confidence_weighted</option>
          <option value="symbolic_override">symbolic_override</option>
          <option value="neural_primary">neural_primary</option>
          <option value="consensus_strict">consensus_strict</option>
        </select>
        <button type="submit" disabled={busy} className={PRIMARY_BTN}>
          {busy ? "Running..." : "Run & Save Experiment"}
        </button>
      </form>

      {lastExp && (
        <div className="mb-6 grid grid-cols-2 gap-4 md:grid-cols-4">
          <MetricBox label="Evaluated Rows" value={lastExp.sample_count} />
          <MetricBox label="Neural Accuracy" value={`${(lastExp.neural_accuracy * 100).toFixed(1)}%`} />
          <MetricBox label="Hybrid Accuracy" value={`${(lastExp.hybrid_accuracy * 100).toFixed(1)}%`} />
          <MetricBox label="Symbolic Overrides" value={lastExp.symbolic_overrides} sub={`Agreements: ${lastExp.agreements}`} />
        </div>
      )}

      <div className="ng-surface p-4">
        <div className="mb-3 text-sm font-medium text-white">Experiment Registry</div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#26362D] text-[#A5B0A9]">
              <tr>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Name</th>
                <th className="py-2 pr-3">Dataset</th>
                <th className="py-2 pr-3">Policy</th>
                <th className="py-2 pr-3 font-mono">Neural</th>
                <th className="py-2 font-mono">Hybrid</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1B2821]">
              {state.experiments.map((e) => (
                <tr key={e.id}>
                  <td className="py-2 pr-3 font-mono text-[#A5B0A9]">{e.id}</td>
                  <td className="py-2 pr-3 text-white">{e.name}</td>
                  <td className="py-2 pr-3 font-mono text-[#8DB99B]">{e.dataset_name}</td>
                  <td className="py-2 pr-3 font-mono text-[#A5B0A9]">{e.decision_policy}</td>
                  <td className="py-2 pr-3 font-mono tabular-nums">{e.neural_accuracy !== null ? `${(e.neural_accuracy * 100).toFixed(1)}%` : "—"}</td>
                  <td className="py-2 font-mono text-[#38A66A] tabular-nums">{e.hybrid_accuracy !== null ? `${(e.hybrid_accuracy * 100).toFixed(1)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

// 9. Dataset Management
export const DatasetsPage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state, onRefresh }) => {
  const [selected, setSelected] = useState(state.datasets[0]?.name || "sample_data.csv");
  const [preview, setPreview] = useState<any>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  useEffect(() => {
    bridgeCall("dataset_preview", { name: selected }).then(setPreview).catch(() => {});
  }, [selected, state.datasets.length]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const res = await bridgeCall("dataset_upload", { filename: file.name, csv_text: text });
    setSelected(res.name);
    setStatusMsg(`Uploaded ${res.name} (${res.row_count} rows).`);
    await onRefresh();
  };

  const handleClean = async () => {
    const res = await bridgeCall("dataset_clean", { name: selected });
    setSelected(res.name);
    setStatusMsg(`Created cleaned dataset ${res.name} (${res.row_count} rows, 0 missing).`);
    await onRefresh();
  };

  return (
    <div>
      <PageHeader
        kicker="Data Ingestion & Hygiene"
        title="Dataset Management"
        description="Inspect CSV schemas, missing cells, duplicate counts, and generate preprocessed datasets."
      />
      {statusMsg && <div className="mb-4 rounded border border-[#38A66A]/50 bg-[#123D2B]/30 p-3 text-xs text-[#8DB99B]">{statusMsg}</div>}

      <div className="mb-6 flex flex-wrap items-center gap-3">
        <select className="rounded-md border border-[#26362D] bg-[#121815] px-3 py-2 text-sm text-white" value={selected} onChange={(e) => setSelected(e.target.value)}>
          {state.datasets.map((d) => <option key={d.id} value={d.name}>{d.name}</option>)}
        </select>
        <label className={SECONDARY_BTN}>
          Upload CSV
          <input type="file" accept=".csv" className="hidden" onChange={handleUpload} />
        </label>
        <button onClick={handleClean} className={PRIMARY_BTN}>
          Clean & Deduplicate Copy
        </button>
      </div>

      {preview && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <MetricBox label="Rows" value={preview.dataset.row_count} />
            <MetricBox label="Columns" value={preview.dataset.column_count} />
            <MetricBox label="Missing Cells" value={preview.dataset.missing_values_count} />
            <MetricBox label="Duplicates" value={preview.dataset.duplicate_rows_count} />
          </div>
          <div className="ng-surface overflow-x-auto p-4">
            <table className="w-full text-left font-mono text-xs">
              <thead className="border-b border-[#26362D] text-[#8DB99B]">
                <tr>
                  {preview.headers.map((h: string) => <th key={h} className="py-2 pr-4">{h}</th>)}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1B2821]">
                {preview.rows.slice(0, 12).map((row: any, idx: number) => (
                  <tr key={idx}>
                    {preview.headers.map((h: string) => (
                      <td key={h} className="py-1.5 pr-4 text-[#E6ECE8]">{row[h] || "—"}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

// 10. Model Evaluation
export const EvaluationPage: React.FC<{ state: WorkspaceState }> = ({ state }) => {
  const [selectedName, setSelectedName] = useState(state.models[0]?.name || "");
  const model = state.models.find((m) => m.name === selectedName) || state.models[0];

  if (!model) {
    return (
      <div>
        <PageHeader kicker="Diagnostics" title="Model Evaluation" description="Train a model first to inspect evaluation metrics." />
      </div>
    );
  }

  const cm = JSON.parse(model.confusion_matrix_json || "[]");
  const labels = JSON.parse(model.class_labels_json || "[]");
  const lossHist = JSON.parse(model.loss_history_json || "[]");

  return (
    <div>
      <PageHeader
        kicker="Benchmarking & Diagnostics"
        title="Model Evaluation"
        description="Inspect precision, recall, F1, ROC-AUC, inference latency, and confusion matrices across saved models."
      />
      <div className="mb-4">
        <select className="rounded-md border border-[#26362D] bg-[#121815] px-3 py-2 text-sm text-white" value={model.name} onChange={(e) => setSelectedName(e.target.value)}>
          {state.models.map((m) => <option key={m.id} value={m.name}>{m.name} ({m.algorithm})</option>)}
        </select>
      </div>
      <div className="mb-6 grid grid-cols-2 gap-4 md:grid-cols-6">
        <MetricBox label="Accuracy" value={`${(model.accuracy * 100).toFixed(1)}%`} />
        <MetricBox label="Precision" value={`${(model.precision_score * 100).toFixed(1)}%`} />
        <MetricBox label="Recall" value={`${(model.recall_score * 100).toFixed(1)}%`} />
        <MetricBox label="F1 Score" value={`${(model.f1_score * 100).toFixed(1)}%`} />
        <MetricBox label="ROC-AUC" value={model.roc_auc ?? "N/A"} />
        <MetricBox label="Latency" value={`${model.inference_time_ms.toFixed(2)} ms`} />
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <ConfusionMatrixHeatmap matrix={cm} labels={labels} title={`Confusion Matrix · ${model.name}`} />
        <LossCurveChart lossHistory={lossHist} title={`Loss Trajectory · ${model.name}`} />
      </div>
    </div>
  );
};

// 11. API Playground
export const ApiPlaygroundPage: React.FC<{
  state: WorkspaceState;
  onRefresh: () => Promise<void>;
}> = ({ state, onRefresh }) => {
  const [endpoint, setEndpoint] = useState("/api/v1/symbolic/infer");
  const [body, setBody] = useState(
    JSON.stringify(
      {
        facts: {
          transaction_amount: 64000,
          location_mismatch: true,
          unusual_activity: true,
          velocity_score: 0.85,
        },
        target_key: "risk_level",
      },
      null,
      2
    )
  );
  const [respJson, setRespJson] = useState<string>("");
  const [newKeyLabel, setNewKeyLabel] = useState("research-client");
  const [createdKey, setCreatedKey] = useState<string | null>(null);

  const sendReq = async () => {
    const isGet = endpoint === "/api/v1/health" || endpoint === "/api/v1/experiments";
    const resp = await fetch(endpoint, {
      method: isGet ? "GET" : "POST",
      headers: { "Content-Type": "application/json" },
      body: isGet ? undefined : body,
    });
    const data = await resp.json();
    setRespJson(JSON.stringify(data, null, 2));
  };

  const generateKey = async () => {
    const res = await bridgeCall<any>("api_key_create", { key_name: newKeyLabel });
    setCreatedKey(res.api_key);
    await onRefresh();
  };

  return (
    <div>
      <PageHeader
        kicker="Programmatic Access & Security"
        title="API Playground"
        description="Provision secrets-backed HMAC API keys and test neuro.gen REST endpoints live."
      />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="ng-surface space-y-3 p-5">
          <div className="text-sm font-medium text-white">Live Endpoint Tester</div>
          <select className={INPUT_CLS} value={endpoint} onChange={(e) => setEndpoint(e.target.value)}>
            <option value="/api/v1/health">GET /api/v1/health</option>
            <option value="/api/v1/symbolic/infer">POST /api/v1/symbolic/infer</option>
            <option value="/api/v1/neural/predict">POST /api/v1/neural/predict</option>
            <option value="/api/v1/hybrid/analyze">POST /api/v1/hybrid/analyze</option>
            <option value="/api/v1/experiments">GET /api/v1/experiments</option>
          </select>
          <textarea className={`${INPUT_CLS} font-mono text-xs`} rows={8} value={body} onChange={(e) => setBody(e.target.value)} />
          <button onClick={sendReq} className={PRIMARY_BTN}>Send Request</button>
          {respJson && <pre className="max-h-64 overflow-auto rounded bg-[#0B0F0D] p-3 text-xs text-[#8DB99B]">{respJson}</pre>}
        </div>

        <div className="ng-surface space-y-4 p-5">
          <div className="text-sm font-medium text-white">API Key Provisioning</div>
          <div className="flex gap-2">
            <input className={INPUT_CLS} value={newKeyLabel} onChange={(e) => setNewKeyLabel(e.target.value)} placeholder="Key label" />
            <button onClick={generateKey} className={PRIMARY_BTN}>Generate Key</button>
          </div>
          {createdKey && (
            <div className="rounded border border-[#38A66A] bg-[#0B0F0D] p-3 font-mono text-xs text-[#8DB99B]">
              Copy once: {createdKey}
            </div>
          )}
          <div className="space-y-2 text-xs">
            {state.api_keys.map((k) => (
              <div key={k.id} className="flex items-center justify-between rounded border border-[#26362D] bg-[#0B0F0D] px-3 py-2 font-mono">
                <span className="text-white">{k.key_name} ({k.key_prefix})</span>
                <span className={k.is_active ? "text-[#38A66A]" : "text-[#A5B0A9]"}>{k.is_active ? "ACTIVE" : "REVOKED"}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

// 12. System Settings
export const SettingsPage: React.FC<{
  state: WorkspaceState;
  reducedMotion: boolean;
  setReducedMotion: (v: boolean) => void;
  particlesEnabled: boolean;
  setParticlesEnabled: (v: boolean) => void;
}> = ({ state, reducedMotion, setReducedMotion, particlesEnabled, setParticlesEnabled }) => (
  <div>
    <PageHeader
      kicker="Environment & Accessibility"
      title="System Settings"
      description="Control motion accessibility, inspect SQLite table storage, and view local Streamlit launch commands."
    />
    <div className="mb-6 grid grid-cols-1 gap-6 md:grid-cols-2">
      <div className="ng-surface space-y-4 p-5">
        <div className="text-sm font-medium text-white">Motion & Visual Preferences</div>
        <label className="flex items-center justify-between text-sm text-[#E6ECE8] cursor-pointer">
          <span>Reduced Motion Mode</span>
          <input type="checkbox" checked={reducedMotion} onChange={(e) => setReducedMotion(e.target.checked)} className="h-4 w-4 accent-[#38A66A]" />
        </label>
        <label className="flex items-center justify-between text-sm text-[#E6ECE8] cursor-pointer">
          <span>Ambient Micro-Particle Field</span>
          <input type="checkbox" checked={particlesEnabled} onChange={(e) => setParticlesEnabled(e.target.checked)} className="h-4 w-4 accent-[#38A66A]" />
        </label>
      </div>
      <div className="ng-surface space-y-2 p-5 text-xs">
        <div className="text-sm font-medium text-white">Local Python / Streamlit Execution</div>
        <pre className="rounded bg-[#0B0F0D] p-3 font-mono text-[#8DB99B]">
{`python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py`}
        </pre>
      </div>
    </div>
    <div className="ng-surface p-5">
      <div className="mb-3 text-sm font-medium text-white">SQLite Table Diagnostics</div>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        {Object.entries(state.table_counts).map(([tbl, cnt]) => (
          <div key={tbl} className="rounded border border-[#26362D] bg-[#0B0F0D] p-3 font-mono text-xs">
            <div className="truncate text-[#A5B0A9]">{tbl}</div>
            <div className="mt-1 text-lg text-white tabular-nums">{cnt}</div>
          </div>
        ))}
      </div>
    </div>
  </div>
);

export type { PageName };
