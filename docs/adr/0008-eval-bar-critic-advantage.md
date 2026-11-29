# Evaluation bar: win chance from the v3 Critic advantage

Status: accepted (2026-11-29).

The Coach panel's evaluation bar used to show V(s) of the Coach's model (the v2 Shipped
model), min-max stretched over the values seen so far in the same match. That bar answers
"is this the best or worst moment of this match so far", not "who is winning": the first Hint
of a match is always the middle, and any small V at a new extreme fills the bar. Measured over
4,000 matches (`cr-rl-eval-bar`), it predicted the winner barely better than chance and was
badly calibrated.

Raw V(s) does not fix this, because it has no "0 = equal" point. At the first tick of a match
v2 says +0.60 on average and v3 −0.04, the two critics disagree on the same position, and v2's V
drifts down to about 0 by 3:00 whoever is winning.

The bar now shows the **Critic advantage** A = V(s from the player's view) − V(s from the
opponent's view), read from the **v3 critic**, mapped to a win chance p = σ(k · A) with
k = 1.676 (`EVAL_BAR_SLOPE` in `cr_rl/coach/eval_bar.py`). k is fitted by a logistic regression
without intercept on the Selection seeds, so A = 0 maps to 50%; the reported numbers are
measured on the Report seeds.

- A is antisymmetric by construction: swapping the players negates it exactly.
- A is 0 on average at the start of a match, and exactly 0 when both hands are equal.
- It predicts the winner far better than the old bar and better than raw V; the v3 critic's A
  does better than v2's. The numbers are in `experiment_runs/eval_bar/results.json` and the
  evaluation-bar experiment in `docs/rl-agent.md`.

## Consequences

- The bar uses the v3 model whatever the Coach uses. Suggestions and move grades (with their ΔV)
  stay on the Coach's model (v2): the Coach validation found v3's ΔV grades worse than v2's, and
  that is a different question from who is winning.
- Key moments and the Match review's evaluation graph follow the bar (#90), so the player sees one
  evaluation: a Key moment is a swing of the bar's win chance of at least `KEY_MOMENT_SWING` = 0.115
  between two Hints, set from the Eval bar check traces to about 12 per match, and the graph plots
  the same win chance. The server samples the bar in every mode, not only in Coach mode; vs bot
  and vs RL no longer read the Coach's V(s) between moves.
- The server reuses the Model catalogue's loaded `v3` entry, so the model is in memory once.
  Without `models/ppo_cr_v3.zip` the Hint carries no bar values, the panel hides the bar and its
  Key moments, and the Match review has no Key moments and no evaluation graph.
- Sampling the bar costs two more forward passes (both players' views) every 0.5 s.
- k belongs to this v3 checkpoint. Replacing the `v3` catalogue file means refitting k with
  `cr-rl-eval-bar`.
