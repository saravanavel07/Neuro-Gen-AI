import React, { useMemo } from "react";
import { KGEntityRecord, KGRelationshipRecord } from "../types";

export const ParticleField: React.FC<{ enabled: boolean; reducedMotion: boolean }> = ({
  enabled,
  reducedMotion,
}) => {
  if (!enabled || reducedMotion) return null;

  const particles = [
    { x: 8, y: 18, size: 3, dur: 18, delay: 0, color: "#38A66A" },
    { x: 16, y: 72, size: 2, dur: 22, delay: -4, color: "#8DB99B" },
    { x: 24, y: 34, size: 2.5, dur: 20, delay: -8, color: "#38A66A" },
    { x: 33, y: 84, size: 3, dur: 25, delay: -2.5, color: "#FFFFFF" },
    { x: 42, y: 22, size: 2, dur: 19, delay: -11, color: "#8DB99B" },
    { x: 51, y: 61, size: 3, dur: 24, delay: -6, color: "#38A66A" },
    { x: 60, y: 14, size: 2, dur: 21, delay: -13, color: "#FFFFFF" },
    { x: 68, y: 76, size: 2.5, dur: 23, delay: -3.5, color: "#8DB99B" },
    { x: 77, y: 42, size: 3, dur: 19, delay: -9.5, color: "#38A66A" },
    { x: 84, y: 88, size: 2, dur: 26, delay: -7, color: "#8DB99B" },
    { x: 91, y: 28, size: 2.5, dur: 20, delay: -5, color: "#FFFFFF" },
    { x: 95, y: 58, size: 2, dur: 22, delay: -12, color: "#38A66A" },
  ];

  return (
    <div className="pointer-events-none fixed inset-0 z-0 overflow-hidden" aria-hidden="true">
      {particles.map((p, idx) => (
        <span
          key={idx}
          style={{
            position: "absolute",
            left: `${p.x}%`,
            top: `${p.y}%`,
            width: `${p.size}px`,
            height: `${p.size}px`,
            borderRadius: "9999px",
            backgroundColor: p.color,
            opacity: 0.28,
            animation: `ngParticleDrift ${p.dur}s ease-in-out ${p.delay}s infinite`,
          }}
        />
      ))}
    </div>
  );
};

export const DnaHelixSvg: React.FC<{
  height?: number;
  compact?: boolean;
  reducedMotion?: boolean;
}> = ({ height = 220, compact = false, reducedMotion = false }) => {
  const rungs = compact ? 8 : 13;
  const width = compact ? 150 : 250;
  const cx = width / 2;
  const amp = compact ? 36 : 60;
  const topPad = 16;
  const stepY = (height - 2 * topPad) / Math.max(rungs - 1, 1);

  const ptsA: [number, number][] = [];
  const ptsB: [number, number][] = [];
  for (let i = 0; i < rungs; i++) {
    const y = topPad + i * stepY;
    const phase = (i / Math.max(rungs - 1, 1)) * 2 * Math.PI;
    const offset = Math.sin(phase) * amp;
    ptsA.push([cx + offset, y]);
    ptsB.push([cx - offset, y]);
  }

  const buildPath = (pts: [number, number][]) => {
    if (!pts.length) return "";
    const parts = [`M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`];
    for (let i = 0; i < pts.length - 1; i++) {
      const [x0, y0] = pts[i];
      const [x1, y1] = pts[i + 1];
      const ym = (y0 + y1) / 2;
      parts.push(`C ${x0.toFixed(1)} ${ym.toFixed(1)}, ${x1.toFixed(1)} ${ym.toFixed(1)}, ${x1.toFixed(1)} ${y1.toFixed(1)}`);
    }
    return parts.join(" ");
  };

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      width={width}
      height={height}
      fill="none"
      aria-label="neuro.gen DNA double helix"
      className="mx-auto block"
    >
      <defs>
        <radialGradient id="ngDnaGlow" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#38A66A" stopOpacity="0.18" />
          <stop offset="100%" stopColor="#0B0F0D" stopOpacity="0" />
        </radialGradient>
      </defs>
      <circle cx={cx} cy={height / 2} r={width * 0.4} fill="url(#ngDnaGlow)" />
      <g
        style={{
          transformOrigin: "center",
          animation: reducedMotion ? "none" : "ngHelixSway 7s ease-in-out infinite",
        }}
      >
        {ptsA.map(([x1, y1], i) => {
          const [x2, y2] = ptsB[i];
          return (
            <line
              key={`r-${i}`}
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              stroke="#8DB99B"
              strokeWidth="1.4"
              strokeDasharray="3 3"
              opacity="0.58"
            />
          );
        })}
        <path d={buildPath(ptsA)} stroke="#38A66A" strokeWidth="2.6" strokeLinecap="round" opacity="0.95" />
        <path d={buildPath(ptsB)} stroke="#FFFFFF" strokeWidth="2.0" strokeLinecap="round" opacity="0.82" />
        {ptsA.map(([x1, y1], i) => {
          const [x2, y2] = ptsB[i];
          return (
            <g key={`n-${i}`}>
              <circle cx={x1} cy={y1} r={compact ? 3.1 : 4.2} fill="#38A66A" stroke="#0B0F0D" strokeWidth="1.2" />
              <circle cx={x2} cy={y2} r={compact ? 2.7 : 3.5} fill="#FFFFFF" stroke="#123D2B" strokeWidth="1.2" opacity="0.92" />
            </g>
          );
        })}
      </g>
    </svg>
  );
};

export const NeuroSymbolicTopologySvg: React.FC<{ reducedMotion?: boolean }> = ({
  reducedMotion = false,
}) => {
  const layers: [number, number][][] = [
    [
      [75, 65],
      [75, 125],
      [75, 185],
      [75, 245],
    ],
    [
      [215, 85],
      [215, 155],
      [215, 225],
    ],
    [
      [355, 110],
      [355, 200],
    ],
  ];
  const symbolicNodes: [number, number, string][] = [
    [510, 75, "Rule R1"],
    [510, 155, "Rule R2"],
    [510, 235, "Logic Gate"],
  ];
  const hx = 665;
  const hy = 155;

  let edgeIdx = 0;

  return (
    <div className="ng-surface p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[#A5B0A9]">
        <span className="font-mono text-[#8DB99B]">Neuro-Symbolic Signal Topology</span>
        <span>Learned Latents · Logical Constraints · Verified Output</span>
      </div>
      <svg viewBox="0 0 745 295" className="h-[260px] w-full rounded-lg bg-[#0B0F0D]">
        <text x="75" y="26" textAnchor="middle" fill="#A5B0A9" fontSize="10" className="font-mono">
          INPUT
        </text>
        <text x="215" y="26" textAnchor="middle" fill="#A5B0A9" fontSize="10" className="font-mono">
          NEURAL LATENT
        </text>
        <text x="355" y="26" textAnchor="middle" fill="#A5B0A9" fontSize="10" className="font-mono">
          PROBS
        </text>
        <text x="510" y="26" textAnchor="middle" fill="#A5B0A9" fontSize="10" className="font-mono">
          SYMBOLIC RULES
        </text>
        <text x="665" y="26" textAnchor="middle" fill="#8DB99B" fontSize="10" className="font-mono">
          OUTPUT
        </text>

        {layers.slice(0, -1).map((layer, lIdx) =>
          layer.flatMap(([x1, y1], aIdx) =>
            layers[lIdx + 1].map(([x2, y2], bIdx) => {
              edgeIdx += 1;
              const pathD = `M ${x1} ${y1} L ${x2} ${y2}`;
              const showPulse = !reducedMotion && edgeIdx % 2 === 0;
              return (
                <g key={`e-${lIdx}-${aIdx}-${bIdx}`}>
                  <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#26362D" strokeWidth="1.3" opacity="0.88" />
                  {showPulse && (
                    <circle r="2.5" fill="#38A66A">
                      <animateMotion
                        dur={`${2.2 + (edgeIdx % 4) * 0.4}s`}
                        begin={`${(edgeIdx % 5) * 0.35}s`}
                        repeatCount="indefinite"
                        path={pathD}
                      />
                    </circle>
                  )}
                </g>
              );
            })
          )
        )}

        {layers[2].flatMap(([nx, ny], nIdx) =>
          symbolicNodes.map(([sx, sy], sIdx) => {
            const pathD = `M ${nx} ${ny} C ${nx + 65} ${ny}, ${sx - 65} ${sy}, ${sx} ${sy}`;
            return (
              <g key={`ns-${nIdx}-${sIdx}`}>
                <path d={pathD} stroke="#123D2B" strokeWidth="1.5" strokeDasharray="4 3" fill="none" />
                {!reducedMotion && (
                  <circle r="2.3" fill="#8DB99B">
                    <animateMotion dur="3.2s" begin={`${(nIdx + sIdx) * 0.4}s`} repeatCount="indefinite" path={pathD} />
                  </circle>
                )}
              </g>
            );
          })
        )}

        {symbolicNodes.map(([sx, sy], idx) => {
          const pathD = `M ${sx} ${sy} C ${sx + 65} ${sy}, ${hx - 65} ${hy}, ${hx} ${hy}`;
          return (
            <g key={`sh-${idx}`}>
              <path d={pathD} stroke="#38A66A" strokeWidth="1.7" fill="none" opacity="0.72" />
              {!reducedMotion && (
                <circle r="2.9" fill="#FFFFFF">
                  <animateMotion dur={`${2.4 + idx * 0.35}s`} repeatCount="indefinite" path={pathD} />
                </circle>
              )}
            </g>
          );
        })}

        <path
          d={`M 355 110 C 455 28, 575 28, ${hx} ${hy - 12}`}
          stroke="#8DB99B"
          strokeWidth="1.3"
          strokeDasharray="5 4"
          fill="none"
          opacity="0.65"
        />

        {layers.map((layer, lIdx) =>
          layer.map(([x, y], nIdx) => (
            <circle
              key={`node-${lIdx}-${nIdx}`}
              cx={x}
              cy={y}
              r="9"
              fill={lIdx < 2 ? "#123D2B" : "#38A66A"}
              stroke={lIdx === 0 ? "#8DB99B" : "#FFFFFF"}
              strokeWidth="1.6"
            />
          ))
        )}

        {symbolicNodes.map(([sx, sy, lbl], idx) => (
          <g key={`sym-${idx}`}>
            <rect x={sx - 36} y={sy - 13} width="72" height="26" rx="5" fill="#121815" stroke="#38A66A" strokeWidth="1.4" />
            <text x={sx} y={sy + 4} textAnchor="middle" fill="#FFFFFF" fontSize="10" className="font-mono">
              {lbl}
            </text>
          </g>
        ))}

        <rect x={hx - 54} y={hy - 19} width="108" height="38" rx="7" fill="#123D2B" stroke="#8DB99B" strokeWidth="1.8" />
        <text x={hx} y={hy + 4} textAnchor="middle" fill="#FFFFFF" fontSize="11" fontWeight="500">
          Hybrid Decision
        </text>
      </svg>
    </div>
  );
};

export const LossCurveChart: React.FC<{
  lossHistory: { epoch: number; train_loss: number; val_loss: number }[];
  title?: string;
}> = ({ lossHistory, title = "Training & Validation Loss" }) => {
  if (!lossHistory.length) {
    return (
      <div className="ng-surface p-4 text-sm text-[#A5B0A9]">
        No epoch loss curve recorded yet.
      </div>
    );
  }
  const w = 520;
  const h = 230;
  const padL = 44;
  const padR = 16;
  const padT = 20;
  const padB = 34;

  const maxLoss = Math.max(...lossHistory.flatMap((d) => [d.train_loss, d.val_loss]), 0.1);
  const minLoss = Math.min(...lossHistory.flatMap((d) => [d.train_loss, d.val_loss]), 0);
  const span = Math.max(maxLoss - minLoss, 0.05);

  const toX = (idx: number) =>
    padL + (idx / Math.max(lossHistory.length - 1, 1)) * (w - padL - padR);
  const toY = (val: number) =>
    h - padB - ((val - minLoss) / span) * (h - padT - padB);

  const trainPath = lossHistory
    .map((d, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(d.train_loss).toFixed(1)}`)
    .join(" ");
  const valPath = lossHistory
    .map((d, i) => `${i === 0 ? "M" : "L"} ${toX(i).toFixed(1)} ${toY(d.val_loss).toFixed(1)}`)
    .join(" ");

  return (
    <div className="ng-surface p-4">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-medium text-white">{title}</span>
        <span className="font-mono text-[#A5B0A9]">
          <span className="text-[#38A66A]">Train</span> · <span className="text-[#8DB99B]">Validation</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full rounded bg-[#0B0F0D]">
        {[0, 0.25, 0.5, 0.75, 1].map((t, idx) => {
          const y = padT + t * (h - padT - padB);
          const lbl = (maxLoss - t * span).toFixed(2);
          return (
            <g key={idx}>
              <line x1={padL} y1={y} x2={w - padR} y2={y} stroke="#1B2821" strokeWidth="1" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fill="#A5B0A9" fontSize="9" className="font-mono">
                {lbl}
              </text>
            </g>
          );
        })}
        <path d={trainPath} fill="none" stroke="#38A66A" strokeWidth="2.2" />
        <path d={valPath} fill="none" stroke="#8DB99B" strokeWidth="1.8" strokeDasharray="4 3" />
        <text x={w / 2} y={h - 8} textAnchor="middle" fill="#A5B0A9" fontSize="10" className="font-mono">
          Epoch (1 – {lossHistory.length})
        </text>
      </svg>
    </div>
  );
};

export const ConfusionMatrixHeatmap: React.FC<{
  matrix: number[][];
  labels: string[];
  title?: string;
}> = ({ matrix, labels, title = "Confusion Matrix" }) => {
  if (!matrix.length || !labels.length) return null;
  const maxVal = Math.max(...matrix.flat(), 1);
  return (
    <div className="ng-surface p-4">
      <div className="mb-3 flex items-center justify-between text-xs">
        <span className="font-medium text-white">{title}</span>
        <span className="font-mono text-[#A5B0A9]">Rows: Actual · Cols: Predicted</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-center font-mono text-xs">
          <thead>
            <tr>
              <th className="p-2 text-left text-[#A5B0A9]">Actual \ Pred</th>
              {labels.map((lbl) => (
                <th key={lbl} className="p-2 text-[#8DB99B]">
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={rIdx}>
                <td className="p-2 text-left font-medium text-[#FFFFFF]">{labels[rIdx]}</td>
                {row.map((val, cIdx) => {
                  const intensity = val / maxVal;
                  const bg = `rgba(56, 166, 106, ${(0.1 + intensity * 0.72).toFixed(2)})`;
                  return (
                    <td
                      key={cIdx}
                      style={{ backgroundColor: bg }}
                      className="border border-[#0B0F0D] p-3 text-sm font-medium text-white tabular-nums"
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export const BarComparisonChart: React.FC<{
  items: { label: string; primary: number; secondary?: number }[];
  title: string;
  primaryLabel?: string;
  secondaryLabel?: string;
  unit?: string;
}> = ({ items, title, primaryLabel = "Value", secondaryLabel, unit = "" }) => {
  const maxVal = Math.max(
    ...items.flatMap((it) => [it.primary, it.secondary ?? 0]),
    1
  );
  return (
    <div className="ng-surface p-4">
      <div className="mb-3 flex items-center justify-between text-xs">
        <span className="font-medium text-white">{title}</span>
        <span className="font-mono text-[#A5B0A9]">
          <span className="text-[#38A66A]">{primaryLabel}</span>
          {secondaryLabel && (
            <>
              {" · "}
              <span className="text-[#8DB99B]">{secondaryLabel}</span>
            </>
          )}
        </span>
      </div>
      <div className="space-y-3">
        {items.map((item, idx) => (
          <div key={idx} className="space-y-1">
            <div className="flex justify-between text-xs">
              <span className="truncate text-[#E6ECE8]">{item.label}</span>
              <span className="font-mono text-[#8DB99B] tabular-nums">
                {item.primary}
                {unit}
                {item.secondary !== undefined ? ` / ${item.secondary}${unit}` : ""}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded bg-[#0B0F0D]">
              <div
                className="h-full rounded bg-[#38A66A]"
                style={{ width: `${Math.min(100, (item.primary / maxVal) * 100)}%` }}
              />
            </div>
            {item.secondary !== undefined && (
              <div className="h-1.5 w-full overflow-hidden rounded bg-[#0B0F0D]">
                <div
                  className="h-full rounded bg-[#8DB99B]"
                  style={{ width: `${Math.min(100, (item.secondary / maxVal) * 100)}%` }}
                />
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};

const TYPE_COLORS: Record<string, string> = {
  Entity: "#FFFFFF",
  Fact: "#8DB99B",
  Model: "#38A66A",
  RuleEngine: "#38A66A",
  Rule: "#D4A74F",
  Inference: "#38A66A",
  Outcome: "#E07A7A",
};

export const KnowledgeGraphSvg: React.FC<{
  entities: KGEntityRecord[];
  relationships: KGRelationshipRecord[];
  highlightedPath: string[];
  layoutMode: string;
}> = ({ entities, relationships, highlightedPath, layoutMode }) => {
  const width = 820;
  const height = 430;

  const positions = useMemo(() => {
    const map = new Map<string, [number, number]>();
    const n = Math.max(entities.length, 1);
    if (layoutMode === "circular") {
      entities.forEach((ent, i) => {
        const angle = (2 * Math.PI * i) / n - Math.PI / 2;
        map.set(ent.name, [width / 2 + Math.cos(angle) * 240, height / 2 + Math.sin(angle) * 155]);
      });
      return map;
    }

    // Layered semantic positioning for crisp readability
    const rankMap: Record<string, number> = {
      Entity: 0,
      Fact: 1,
      Model: 2,
      Rule: 2,
      RuleEngine: 3,
      Inference: 4,
      Outcome: 5,
    };
    const buckets: Record<number, KGEntityRecord[]> = {};
    entities.forEach((e) => {
      const r = rankMap[e.entity_type] ?? 2;
      if (!buckets[r]) buckets[r] = [];
      buckets[r].push(e);
    });
    const cols = Object.keys(buckets).map(Number).sort((a, b) => a - b);
    cols.forEach((colKey, colIdx) => {
      const group = buckets[colKey];
      const x = 85 + (colIdx / Math.max(cols.length - 1, 1)) * (width - 170);
      group.forEach((ent, rowIdx) => {
        const y = ((rowIdx + 1) / (group.length + 1)) * (height - 40) + 20;
        map.set(ent.name, [x, y]);
      });
    });
    return map;
  }, [entities, layoutMode]);

  const pathEdges = useMemo(() => {
    const set = new Set<string>();
    for (let i = 0; i < highlightedPath.length - 1; i++) {
      set.add(`${highlightedPath[i]}->${highlightedPath[i + 1]}`);
    }
    return set;
  }, [highlightedPath]);

  const pathNodes = new Set(highlightedPath);

  return (
    <div className="ng-surface p-3">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-[420px] w-full rounded-lg bg-[#0B0F0D]">
        <defs>
          <marker id="ngArrow" viewBox="0 0 10 10" refX="14" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#38A66A" />
          </marker>
        </defs>
        {relationships.map((rel) => {
          const p1 = positions.get(rel.source_name);
          const p2 = positions.get(rel.target_name);
          if (!p1 || !p2) return null;
          const isHi = pathEdges.has(`${rel.source_name}->${rel.target_name}`);
          const mx = (p1[0] + p2[0]) / 2;
          const my = (p1[1] + p2[1]) / 2;
          return (
            <g key={rel.id}>
              <line
                x1={p1[0]}
                y1={p1[1]}
                x2={p2[0]}
                y2={p2[1]}
                stroke={isHi ? "#38A66A" : "#26362D"}
                strokeWidth={isHi ? 2.6 : 1.2}
                markerEnd="url(#ngArrow)"
              />
              <text x={mx} y={my - 4} textAnchor="middle" fill={isHi ? "#8DB99B" : "#6F7E75"} fontSize="8" className="font-mono">
                {rel.relation_type}
              </text>
            </g>
          );
        })}
        {entities.map((ent) => {
          const pos = positions.get(ent.name);
          if (!pos) return null;
          const isHi = pathNodes.has(ent.name);
          const color = TYPE_COLORS[ent.entity_type] || "#8DB99B";
          return (
            <g key={ent.id}>
              <circle
                cx={pos[0]}
                cy={pos[1]}
                r={isHi ? 12 : 9}
                fill={color}
                stroke={isHi ? "#FFFFFF" : "#0B0F0D"}
                strokeWidth={isHi ? 2.4 : 1.5}
              />
              <text x={pos[0]} y={pos[1] - 14} textAnchor="middle" fill="#E6ECE8" fontSize="10">
                {ent.name}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
