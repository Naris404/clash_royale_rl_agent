import { gradeLabel, Strings } from "../i18n";
import type { EvaluationSample, MatchEndDetail } from "../net/types";

interface Props {
  detail: MatchEndDetail;
  strings: Strings;
  lang: "pl" | "en";
  selected: number | null;
  onSelect: (index: number) => void;
}

const WIDTH = 320;
const HEIGHT = 120;
const PAD = 8;
const LABEL_WIDTH = 28; // room on the left for the 0/50/100% labels
const WIN_PROB_TICKS = [0, 0.5, 1];

/** The win chance at `time`, linear between the samples and held flat outside them. */
function winProbAt(samples: EvaluationSample[], time: number): number {
  const next = samples.findIndex((s) => s.time >= time);
  if (next === -1) return samples[samples.length - 1].win_prob;
  if (next === 0) return samples[0].win_prob;
  const a = samples[next - 1];
  const b = samples[next];
  return a.win_prob + ((time - a.time) / (b.time - a.time)) * (b.win_prob - a.win_prob);
}

/** The evaluation bar's win chance over the match (50% = even); the player's moves are clickable dots. */
export function EvaluationGraph({ detail, strings, lang, selected, onSelect }: Props) {
  const samples = detail.evaluation ?? [];
  if (samples.length === 0) {
    return <p className="graph-note">{strings.evaluation_needs_model}</p>;
  }

  const duration = Math.max(detail.time, samples[samples.length - 1].time, 1);
  const x = (time: number) => LABEL_WIDTH + (time / duration) * (WIDTH - LABEL_WIDTH - PAD);
  const y = (winProb: number) => PAD + (1 - winProb) * (HEIGHT - 2 * PAD);
  const line = samples.map((s) => `${x(s.time).toFixed(1)},${y(s.win_prob).toFixed(1)}`).join(" ");

  return (
    <div className="summary-section">
      <h3>{strings.evaluation_graph}</h3>
      <svg className="eval-graph" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={strings.evaluation_graph}>
        {WIN_PROB_TICKS.map((p) => (
          <text key={p} className="eval-axis" x={LABEL_WIDTH - 4} y={y(p)}>
            {p * 100}%
          </text>
        ))}
        <line className="eval-even" x1={LABEL_WIDTH} x2={WIDTH - PAD} y1={y(0.5)} y2={y(0.5)} />
        <polyline className="eval-line" points={line} />
        {detail.key_moments.map((km, i) => {
          const cx = x(km.time);
          const cy = y(km.win_prob);
          return (
            <polygon
              key={`km-${i}`}
              className={km.swing >= 0 ? "km-good" : "km-bad"}
              points={`${cx},${cy - 5} ${cx + 4},${cy} ${cx},${cy + 5} ${cx - 4},${cy}`}
            >
              <title>{km.note}</title>
            </polygon>
          );
        })}
        {detail.move_log.map((move, i) => {
          const cx = x(move.time);
          const cy = y(winProbAt(samples, move.time));
          return (
            <g
              key={`move-${i}`}
              className={`eval-dot grade-${move.grade}${i === selected ? " selected" : ""}`}
              role="button"
              tabIndex={0}
              aria-label={`${move.card}, ${gradeLabel(move.grade, lang)}`}
              onClick={() => onSelect(i)}
              onKeyDown={(e) => e.key === "Enter" && onSelect(i)}
            >
              <circle className="eval-hit" cx={cx} cy={cy} r={10} />
              <circle className="eval-mark" cx={cx} cy={cy} r={i === selected ? 6 : 4} />
            </g>
          );
        })}
      </svg>
      <div className="move-detail">{strings.evaluation_graph_hint}</div>
    </div>
  );
}
