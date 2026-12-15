/** Basic strategy chart (hard / soft / pairs) rendered from BasicStrategy.chart(). */
import type { StrategyChart, StrategyCode } from "../api/types";
import { cx } from "./ui";

const CODE_STYLE: Record<string, { bg: string; fg: string; label: string }> = {
  H: { bg: "#3b1d22", fg: "#fca5a5", label: "H" },
  S: { bg: "#3a3214", fg: "#fde68a", label: "S" },
  Dh: { bg: "#123524", fg: "#86efac", label: "Dh" },
  Ds: { bg: "#0f3a2a", fg: "#6ee7b7", label: "Ds" },
  P: { bg: "#13294a", fg: "#93c5fd", label: "P" },
  Rh: { bg: "#2d2140", fg: "#d8b4fe", label: "Rh" },
  Rs: { bg: "#2d2140", fg: "#d8b4fe", label: "Rs" },
  Rp: { bg: "#2d2140", fg: "#d8b4fe", label: "Rp" },
};

function codeStyle(code: StrategyCode) {
  return CODE_STYLE[code] ?? { bg: "#1a212b", fg: "#9aa5b4", label: code };
}

function Grid({ title, rows, upcards }: { title: string; rows: Record<string, StrategyCode[]>; upcards: string[] }) {
  const entries = Object.entries(rows);
  return (
    <table className="border-collapse text-[11px] font-mono" aria-label={`${title} basic strategy`}>
      <caption className="text-left label pb-1">{title}</caption>
      <thead>
        <tr>
          <th scope="col" className="px-1 h-5 text-fg-mute text-left font-semibold w-11 whitespace-nowrap" title="Player hand \ dealer up card">
            P\D
          </th>
          {upcards.map((u) => (
            <th key={u} scope="col" className="w-[30px] h-5 text-fg-dim font-semibold text-center">
              {u}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {entries.map(([hand, codes]) => (
          <tr key={hand}>
            <th scope="row" className="px-1 h-[19px] text-fg-dim text-left font-semibold whitespace-nowrap">
              {hand}
            </th>
            {codes.map((c, i) => {
              const s = codeStyle(c);
              return (
                <td
                  key={i}
                  className="text-center h-[19px] w-[28px] border border-ink-950 font-semibold"
                  style={{ background: s.bg, color: s.fg }}
                  title={`${hand} vs ${upcards[i] ?? "?"}: ${c}`}
                >
                  {s.label}
                </td>
              );
            })}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function StrategyGrid({ chart, className }: { chart: StrategyChart; className?: string }) {
  return (
    <div className={cx("flex flex-col gap-3", className)}>
      <div className="flex flex-wrap gap-x-6 gap-y-4 items-start">
        <Grid title="Hard totals" rows={chart.hard} upcards={chart.upcards} />
        <Grid title="Soft totals" rows={chart.soft} upcards={chart.upcards} />
        <Grid title="Pairs" rows={chart.pairs} upcards={chart.upcards} />
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px]">
        {Object.entries(chart.legend).map(([code, text]) => {
          const s = codeStyle(code);
          return (
            <span key={code} className="inline-flex items-center gap-1.5">
              <span className="inline-flex items-center justify-center w-6 h-4 font-mono font-semibold text-[10px]" style={{ background: s.bg, color: s.fg }}>
                {code}
              </span>
              <span className="text-fg-dim">{text}</span>
            </span>
          );
        })}
      </div>
      <div className="text-[11px] text-fg-mute">
        Basis: {chart.basis}. Rules {chart.rules}. Basic-strategy expectation{" "}
        <span className="num text-fg-dim">{(chart.expected_return * 100).toFixed(3)}%</span>.
      </div>
    </div>
  );
}
