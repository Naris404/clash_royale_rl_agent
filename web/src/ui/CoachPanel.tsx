import type { GameStore } from "../game/store";
import { betterPlacement, formatAdvantage, formatTime, gradeLabel, Lang, Strings } from "../i18n";

interface Props {
  store: GameStore;
  lang: Lang;
  strings: Strings;
}

/** Coach panel: hint, the last move's grade, position eval bar, key moments. */
export function CoachPanel({ store, lang, strings }: Props) {
  const hint = store.hint;
  const feedback = store.lastFeedback;
  const winProb = hint?.win_prob;
  const advantage = hint?.advantage;

  return (
    <aside className="coach-panel">
      <h2 className="coach-title">🧠 {strings.coach}</h2>

      <div className="coach-hint">
        {hint ? (
          <>
            <div className="coach-hint-main">{hint.hint}</div>
            <div className="coach-hint-reason">{hint.reason}</div>
            {hint.top && hint.top.length > 1 && (
              <div className="coach-alts">
                {hint.top.slice(1, 3).map((alt, i) => (
                  <span key={i} className="coach-alt">
                    {alt.card ?? "·"} {(alt.prob * 100).toFixed(0)}%
                  </span>
                ))}
              </div>
            )}
          </>
        ) : (
          <div className="coach-hint-reason">{strings.coach_waiting}</div>
        )}
      </div>

      {feedback && (
        <div className="coach-last-move">
          <div className="eval-label">{strings.last_move}</div>
          <div className={`grade-${feedback.grade}`}>
            {gradeLabel(feedback.grade, lang)} — {feedback.card}
          </div>
          {feedback.grade !== "best" && feedback.better_zone != null && (
            <div className="coach-hint-reason">{betterPlacement(feedback.card, feedback.better_zone, lang)}</div>
          )}
        </div>
      )}

      {winProb != null && advantage != null && (
        <div className="eval-section" title={`${strings.eval_bar_tooltip} (${Math.round(winProb * 100)}%)`}>
          <div className="eval-label">{strings.eval_bar}</div>
          <div className="eval-bar">
            <div className="eval-mid" />
            <div
              className={`eval-fill ${winProb >= 0.5 ? "eval-good" : "eval-bad"}`}
              style={{
                height: `${Math.abs(winProb - 0.5) * 100}%`,
                [winProb >= 0.5 ? "bottom" : "top"]: "50%",
              } as React.CSSProperties}
            />
          </div>
          <div className={`eval-score ${advantage >= 0 ? "eval-score-good" : "eval-score-bad"}`}>
            {formatAdvantage(advantage, lang)}
          </div>
        </div>
      )}

      {winProb != null && (
        // Key moments are swings of the bar's win chance, so they are hidden with the bar
        <div className="key-moments">
          <div className="eval-label">{strings.key_moments}</div>
          {store.keyMoments.length === 0 ? (
            <div className="coach-hint-reason">{strings.no_key_moments}</div>
          ) : (
            <ul>
              {[...store.keyMoments].reverse().map((moment, i) => (
                <li key={i} className={moment.swing >= 0 ? "km-good" : "km-bad"}>
                  {formatTime(moment.time)} — {moment.note}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </aside>
  );
}
