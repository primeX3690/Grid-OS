import { useState } from "react";
import { Card } from "./components";

type BreakerId = "CB-101" | "CB-201";

const BREAKERS: { id: BreakerId; x: number; y: number; state: "closed" | "open" }[] = [
  { id: "CB-101", x: 154, y: 91, state: "closed" },
  { id: "CB-201", x: 354, y: 177, state: "open" },
];

export function SubstationSLD() {
  const [selected, setSelected] = useState<BreakerId | null>(null);
  const select = (id: BreakerId) => setSelected((current) => current === id ? null : id);
  return (
    <Card id="p_sld" wide title="Substation single-line diagram · read-only">
      <p className="sld-disclaimer">Illustrative topology and sample states; no live field telemetry or breaker control is connected.</p>
      <svg className="sld" viewBox="0 0 540 330" role="img" aria-label="Read-only substation single-line diagram">
        <defs>
          <marker id="sld-arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
            <path d="M0,0 L0,6 L7,3 z" fill="currentColor" />
          </marker>
        </defs>
        <text x="20" y="33" className="sld-label">132 kV BUS A</text>
        <line x1="20" y1="58" x2="510" y2="58" className="sld-bus" />
        <text x="20" y="232" className="sld-label">33 kV BUS B</text>
        <line x1="20" y1="258" x2="510" y2="258" className="sld-bus" />

        <line x1="180" y1="58" x2="180" y2="91" className="sld-wire" />
        <line x1="180" y1="115" x2="180" y2="131" className="sld-wire" />
        <line x1="180" y1="198" x2="180" y2="258" className="sld-wire" />
        <circle cx="180" cy="151" r="20" className="sld-transformer" />
        <circle cx="180" cy="178" r="20" className="sld-transformer" />
        <text x="205" y="169" className="sld-label">T1 · 40 MVA</text>
        <line x1="180" y1="120" x2="180" y2="128" className="sld-flow" markerEnd="url(#sld-arrow)" />

        <line x1="380" y1="58" x2="380" y2="177" className="sld-wire" />
        <line x1="380" y1="201" x2="380" y2="258" className="sld-wire" />
        <line x1="380" y1="112" x2="380" y2="144" className="sld-flow" markerEnd="url(#sld-arrow)" />
        <text x="395" y="157" className="sld-label">FEEDER 2</text>
        {BREAKERS.map((breaker) => (
          <g
            key={breaker.id}
            className="sld-breaker"
            role="button"
            tabIndex={0}
            aria-label={`Select ${breaker.id}, sample state ${breaker.state}`}
            onClick={() => select(breaker.id)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                select(breaker.id);
              }
            }}
          >
            <rect x={breaker.x} y={breaker.y} width="52" height="24" rx="4" />
            {breaker.state === "closed"
              ? <line x1={breaker.x + 12} y1={breaker.y + 12} x2={breaker.x + 40} y2={breaker.y + 12} />
              : <line x1={breaker.x + 12} y1={breaker.y + 16} x2={breaker.x + 40} y2={breaker.y + 7} />}
            <text x={breaker.x + 26} y={breaker.y - 7} textAnchor="middle" className="sld-label">{breaker.id}</text>
            <text x={breaker.x + 26} y={breaker.y + 41} textAnchor="middle" className="sld-state">{breaker.state.toUpperCase()}</text>
          </g>
        ))}
      </svg>
      <div className="sld-detail" aria-live="polite">
        {selected ? `${selected} selected · sample status only. Breaker commands are disabled in this diagram.` : "Select a breaker symbol to inspect its sample status."}
      </div>
    </Card>
  );
}
