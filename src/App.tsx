/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useCallback, useEffect, useState } from "react";
import { DnaHelixSvg, NeuroSymbolicTopologySvg, ParticleField } from "./components/Visuals";
import {
  ApiPlaygroundPage,
  DashboardPage,
  DatasetsPage,
  EvaluationPage,
  ExperimentsPage,
  ExplanationsPage,
  HybridEnginePage,
  KnowledgeGraphPage,
  NeuralEnginePage,
  SettingsPage,
  SymbolicEnginePage,
} from "./components/WorkspacePages";
import { PageName, WorkspaceState } from "./types";

const PAGES: PageName[] = [
  "Home / Overview",
  "Intelligence Dashboard",
  "Neural Engine",
  "Symbolic Reasoning Engine",
  "Hybrid Intelligence Engine",
  "Knowledge Graph",
  "Decision Explanation",
  "Experiment Laboratory",
  "Dataset Management",
  "Model Evaluation",
  "API Playground",
  "System Settings",
];

export default function App() {
  const [activePage, setActivePage] = useState<PageName>("Home / Overview");
  const [showArchitecture, setShowArchitecture] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [particlesEnabled, setParticlesEnabled] = useState(true);
  const [state, setState] = useState<WorkspaceState | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const fetchState = useCallback(async () => {
    try {
      const resp = await fetch("/api/bridge/state");
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to load Python engine state");
      }
      setState(data);
      setLoadError(null);
    } catch (e) {
      setLoadError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchState();
  }, [fetchState]);

  const summary = state?.summary ?? {
    total_experiments: 0,
    active_models: 0,
    available_datasets: 0,
    active_rules: 0,
    hybrid_decisions: 0,
    avg_neural_accuracy: null,
    best_neural_accuracy: null,
  };

  return (
    <div className={`ng-scientific-bg min-h-screen text-white ${reducedMotion ? "ng-reduced-motion" : ""}`}>
      <ParticleField enabled={particlesEnabled} reducedMotion={reducedMotion} />

      <div className="relative z-10 flex min-h-screen flex-col lg:flex-row">
        {/* Scientific Sidebar */}
        <aside className="w-full shrink-0 border-b border-[#26362D] bg-[#0E1411]/95 px-4 py-5 lg:w-64 lg:border-b-0 lg:border-r">
          <div className="mb-5 text-center">
            <DnaHelixSvg height={96} compact reducedMotion={reducedMotion} />
            <div className="mt-2 font-display text-lg font-semibold tracking-tight text-white">
              neuro<span className="text-[#38A66A]">.gen</span>
            </div>
            <div className="text-[11px] text-[#A5B0A9]">Neuro-Symbolic Platform</div>
          </div>

          <nav className="flex flex-wrap gap-1 lg:flex-col">
            {PAGES.map((page) => {
              const active = activePage === page;
              return (
                <button
                  key={page}
                  onClick={() => setActivePage(page)}
                  className={`w-full rounded-md px-3 py-2 text-left text-xs transition-colors whitespace-nowrap truncate cursor-pointer ${
                    active
                      ? "border border-[#38A66A]/60 bg-[#123D2B]/70 font-medium text-white"
                      : "border border-transparent text-[#A5B0A9] hover:border-[#26362D] hover:bg-[#121815] hover:text-white"
                  }`}
                >
                  {page}
                </button>
              );
            })}
          </nav>

          <div className="mt-6 hidden border-t border-[#26362D] pt-4 text-[11px] text-[#A5B0A9] lg:block">
            Python Engine · SQLite · PyTorch &amp; Streamlit Source Ready
          </div>
        </aside>

        {/* Main Workspace Canvas */}
        <main className="flex-1 px-6 py-7 lg:px-10">
          {loading && !state ? (
            <div className="ng-surface p-8 text-sm text-[#A5B0A9]">
              Initializing Python Neuro-Symbolic engine &amp; SQLite database...
            </div>
          ) : loadError && !state ? (
            <div className="ng-surface border-[#D96B6B]/50 p-6 text-sm text-[#F09C9C]">
              Failed to connect to Python bridge: {loadError}
            </div>
          ) : activePage === "Home / Overview" ? (
            <div className="space-y-8">
              <div className="grid grid-cols-1 items-stretch gap-8 lg:grid-cols-12">
                <div className="flex flex-col justify-between lg:col-span-7">
                  <div>
                    <div className="font-mono text-xs text-[#38A66A]">
                      Neuro-Symbolic Intelligence Platform · Python Native
                    </div>
                    <h1
                      className="mt-3 max-w-2xl text-3xl font-medium leading-tight text-white lg:text-4xl"
                      style={{ textWrap: "balance" }}
                    >
                      Where Neural Intelligence Meets Symbolic Reasoning.
                    </h1>
                    <p className="mt-3 max-w-xl text-sm leading-relaxed text-[#A5B0A9]">
                      An integrated intelligence environment combining learned representations,
                      structured knowledge and logical inference.
                    </p>

                    <div className="mt-6 flex flex-wrap gap-3">
                      <button
                        onClick={() => setActivePage("Intelligence Dashboard")}
                        className="rounded-md border border-[#38A66A] bg-[#123D2B] px-5 py-2.5 text-xs font-medium text-white transition-colors hover:bg-[#19533B] whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        Launch Workspace
                      </button>
                      <button
                        onClick={() => setShowArchitecture((v) => !v)}
                        className="rounded-md border border-[#26362D] bg-[#121815] px-5 py-2.5 text-xs font-medium text-[#E6ECE8] transition-colors hover:border-[#38A66A] whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        Explore Architecture
                      </button>
                    </div>
                  </div>

                  <div className="mt-8 grid grid-cols-2 gap-4 border-t border-[#26362D] pt-5 sm:grid-cols-4">
                    <div>
                      <div className="text-xs text-[#A5B0A9]">Registered Models</div>
                      <div className="mt-1 font-mono text-xl text-white tabular-nums">{summary.active_models}</div>
                    </div>
                    <div>
                      <div className="text-xs text-[#A5B0A9]">Active Rules</div>
                      <div className="mt-1 font-mono text-xl text-[#8DB99B] tabular-nums">{summary.active_rules}</div>
                    </div>
                    <div>
                      <div className="text-xs text-[#A5B0A9]">Hybrid Decisions</div>
                      <div className="mt-1 font-mono text-xl text-[#38A66A] tabular-nums">{summary.hybrid_decisions}</div>
                    </div>
                    <div>
                      <div className="text-xs text-[#A5B0A9]">Datasets</div>
                      <div className="mt-1 font-mono text-xl text-white tabular-nums">{summary.available_datasets}</div>
                    </div>
                  </div>
                </div>

                <div className="ng-surface flex flex-col justify-between p-5 lg:col-span-5">
                  <div className="flex items-center justify-between border-b border-[#26362D] pb-3 text-xs">
                    <span className="font-medium text-white">neuro.gen Helix Core</span>
                    <span className="font-mono text-[#8DB99B]">Dual-Strand Architecture</span>
                  </div>
                  <div className="my-4">
                    <DnaHelixSvg height={215} reducedMotion={reducedMotion} />
                  </div>
                  <div className="text-center text-xs text-[#A5B0A9]">
                    Strand A: Neural Representation · Strand B: Symbolic Axioms
                  </div>
                </div>
              </div>

              <NeuroSymbolicTopologySvg reducedMotion={reducedMotion} />

              {showArchitecture && (
                <div className="ng-surface space-y-4 p-5">
                  <div className="flex items-center justify-between border-b border-[#26362D] pb-3">
                    <span className="text-sm font-medium text-white">6-Stage Neuro-Symbolic Execution Pipeline</span>
                    <button
                      onClick={() => setActivePage("Hybrid Intelligence Engine")}
                      className="text-xs text-[#38A66A] hover:underline cursor-pointer"
                    >
                      Open Hybrid Engine →
                    </button>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-[#8DB99B]">
                    <span>1. Input Data</span><span>→</span>
                    <span>2. Preprocessing</span><span>→</span>
                    <span>3. Neural Prediction</span><span>→</span>
                    <span>4. Symbolic Evaluation</span><span>→</span>
                    <span>5. Conflict Resolution</span><span>→</span>
                    <span className="text-white">6. Explainable Output</span>
                  </div>
                  <p className="text-xs text-[#A5B0A9]">
                    Every prediction flows through deterministic preprocessing, neural probability estimation, prioritized
                    forward-chaining IF-THEN inference, conflict arbitration, and SQLite audit logging.
                  </p>
                </div>
              )}

              <div>
                <h2 className="mb-4 text-lg font-medium text-white">Core Scientific Pillars</h2>
                <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                  <div className="ng-surface-interactive p-5">
                    <div className="mb-2 text-xs font-mono text-[#8DB99B]">01 · Neural Representation</div>
                    <div className="mb-2 text-base font-medium text-white">Learned Pattern Engine</div>
                    <p className="text-xs leading-relaxed text-[#A5B0A9]">
                      Trains multi-layer neural classifiers on tabular CSV datasets with automated imputation,
                      scaling, loss trajectories, and confusion matrices.
                    </p>
                  </div>
                  <div className="ng-surface-interactive p-5">
                    <div className="mb-2 text-xs font-mono text-[#8DB99B]">02 · Symbolic Inference</div>
                    <div className="mb-2 text-base font-medium text-white">Deterministic Logic Engine</div>
                    <p className="text-xs leading-relaxed text-[#A5B0A9]">
                      Evaluates prioritized IF-THEN rules, AND/OR clauses, multi-hop chaining, conflict detection,
                      and interactive knowledge graph traversals.
                    </p>
                  </div>
                  <div className="ng-surface-interactive p-5">
                    <div className="mb-2 text-xs font-mono text-[#38A66A]">03 · Hybrid Arbitration</div>
                    <div className="mb-2 text-base font-medium text-white">Explainable Decision Core</div>
                    <p className="text-xs leading-relaxed text-[#A5B0A9]">
                      Reconciles neural confidence against domain rules using configurable policies, persisting
                      transparent audit trails in SQLite.
                    </p>
                  </div>
                </div>
              </div>
            </div>
          ) : state ? (
            <>
              {activePage === "Intelligence Dashboard" && <DashboardPage state={state} onRefresh={fetchState} />}
              {activePage === "Neural Engine" && <NeuralEnginePage state={state} onRefresh={fetchState} />}
              {activePage === "Symbolic Reasoning Engine" && <SymbolicEnginePage state={state} onRefresh={fetchState} />}
              {activePage === "Hybrid Intelligence Engine" && <HybridEnginePage state={state} onRefresh={fetchState} />}
              {activePage === "Knowledge Graph" && <KnowledgeGraphPage state={state} onRefresh={fetchState} />}
              {activePage === "Decision Explanation" && <ExplanationsPage state={state} />}
              {activePage === "Experiment Laboratory" && <ExperimentsPage state={state} onRefresh={fetchState} />}
              {activePage === "Dataset Management" && <DatasetsPage state={state} onRefresh={fetchState} />}
              {activePage === "Model Evaluation" && <EvaluationPage state={state} />}
              {activePage === "API Playground" && <ApiPlaygroundPage state={state} onRefresh={fetchState} />}
              {activePage === "System Settings" && (
                <SettingsPage
                  state={state}
                  reducedMotion={reducedMotion}
                  setReducedMotion={setReducedMotion}
                  particlesEnabled={particlesEnabled}
                  setParticlesEnabled={setParticlesEnabled}
                />
              )}
            </>
          ) : null}
        </main>
      </div>
    </div>
  );
}
