# Move grades from the Placement advantage, not ΔV

Status: accepted (2026-11-30).

The Coach graded a move it would not play itself by its value change ΔV = V(after the play and
3 passive ticks) − V(before). The [Coach validation](../rl-agent.md#coach-validation) showed that ΔV
does not read the move: on the 200 Report seeds × 5 ε × 4 opponents, a `LogicAgent` move and a
random move get practically the same ΔV (move AUC 0.50 for v2, 0.53 for v3). ΔV follows the state of
the match instead, and for v3 it points the wrong way: ΔV falls when the player is already ahead, so
v3's grades rank lost matches above won ones (stratified pair accuracy 43.9%).

We replayed the same design with other signals, the opponent acting in the look-ahead (a copy of the
real player 1) and the player waiting, at horizons of 0.3, 1, 3, 5 and 10 s. ΔV stayed at a move AUC
of 0.49–0.55 at every horizon. Comparing the move with the other zones of the same card did much
better. With the v3 critic the best horizon is 3 s (move AUC 0.661 [0.656, 0.666]; 0.623 at 0.3 s,
0.609 at 1 s, 0.610 at 5 s) and 10 s is the worst (0.555): longer look-aheads read the match's
future, not the move.

## Decision

A non-best move is graded by its **Placement advantage**: from copies of the board, the move goes in
as a pending play at its exact position, and so does the same card at the aim of each of its legal
zones; every copy plays 30 ticks (3 s, `PLACEMENT_ROLLOUT_TICKS`) with the player waiting and a copy
of the opponent acting (a `ScheduledAgent` twin sharing the frozen model, or a deep copy of a bot
with its RNG state). Placement advantage = V(move) − mean V over the card's zones, V from the
player's view with the Coach's model, in one batched forward pass.

- The policy's own move is still *best*. Otherwise a blunder at or below the blunder threshold, an
  inaccuracy at or below the inaccuracy threshold, else good.
- Thresholds are per Coach model (`PLACEMENT_THRESHOLDS`, keyed by Model catalogue id; v3 is the
  default): the 10% and 25% quantiles of the Placement advantage over the Noisy proxy's moves at
  ε = 0 on the Selection seeds, measured by `cr-rl-coach-validate`: v3 −0.0616 / −0.0129, the v2
  Shipped model −0.0703 / −0.0189. With them v3's grades rank won above lost matches in 53.1% of
  pairs within one (ε, opponent) cell (43.9% with ΔV), and the match grade falls with ε at
  Spearman ρ −0.428 (−0.224 with ΔV).
- The **Better placement** is the card's zone with the highest V, reported when it is not the move's
  own zone and beats the move.
- Without an opponent (callers other than the server and the validation) a fresh `LogicAgent` acts.

## Consequences

- A grade judges where the card went, not which card was played or whether to play at all: every
  zone in the comparison plays the same card at the same moment. The Hint still shows the policy's
  own move.
- Grading looks 3 s ahead with the opponent, so it costs about 26 ms per move on one thread (mean
  over `LogicAgent`, `RandomAgent` and v3 opponents; p95 about 40 ms), under the session lock. It
  never changes the real board or the real opponent: rollouts use copies only.
- The wire field `delta_value` is gone: the feedback message and the Match review's move log carry
  `placement_advantage` and `better_zone` instead (and drop `value_before` / `value_after`), and the
  Match review ranks strongest and weakest moves by Placement advantage.
- Thresholds belong to a checkpoint and to the rollout horizon. Replacing a Coach model or changing
  `PLACEMENT_ROLLOUT_TICKS` means rerunning `cr-rl-coach-validate` and copying its calibrated values.
