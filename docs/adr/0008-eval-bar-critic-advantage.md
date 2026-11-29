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

- The bar uses the v3 model whatever the Coach uses. Suggestions, move grades, Key moments and
  the Match review's evaluation stay on the Coach's model (v2): the Coach validation found v3's
  ΔV grades worse than v2's, and that is a different question from who is winning.
- The server reuses the Model catalogue's loaded `v3` entry, so the model is in memory once.
  Without `models/ppo_cr_v3.zip` the Hint carries no bar values and the panel hides the bar.
- A Hint costs two more forward passes (both players' views), every 0.5 s in Coach mode.
- k belongs to this v3 checkpoint. Replacing the `v3` catalogue file means refitting k with
  `cr-rl-eval-bar`.
