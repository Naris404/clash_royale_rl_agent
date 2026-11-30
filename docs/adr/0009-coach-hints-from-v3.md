# Coach Hints from the v3 model

Status: accepted (2026-11-30).

The Coach's Hints (the policy's most likely move and its top 3), the `best` grade (the player made
the Hint's move) and the best card and zone in move feedback came from the v2 Shipped model. v3 missed
its target against `LogicAgent` (ADR-0007), so it stayed out of the Coach, and the evaluation bar was the
only part that read it (ADR-0008). Whether a Hint is worth following is a different question from whether
the model wins against the rule-based bot, and it had not been measured.

## Decision

The Coach uses the Model catalogue's `v3` entry (`COACH_MODEL_ID` in `cr_rl/server/model_catalogue.py`)
in every mode, whatever RL Opponent the player picked. The Shipped model stays the default RL Opponent.

## Evidence

`cr-rl-hint-check` (`cr_rl/experiments/hint_check.py`) plays a **Hinted proxy**: `LogicAgent` that,
whenever it plays, plays the Coach's Hint instead with probability p (the Coach model's most likely legal
card play; the timing stays LogicAgent's). At p = 0 it is the Coach validation's ε = 0 match. On the 200
Report seeds against `LogicAgent`, `RandomAgent`, v2 and v3 (7,200 matches), the win rate over all
opponents is:

| p | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| v2 Hints | 43.1% | 39.9% | 42.1% | 51.5% | 59.8% |
| v3 Hints | 43.1% | 42.4% | 42.4% | 52.4% | 69.5% |
| random plays (Noisy proxy, same rate) | 43.1% | 36.1% | 27.0% | 22.4% | 19.1% |

Following every v3 Hint adds 26.4 points [22.0, 30.6] (paired by seed) against 16.6 [12.2, 20.9] for v2.
At p = 1, v3's Hints win more against v2 (58.0% against 36.5%), v3 (49.0% against 35.0%) and `RandomAgent`
(97.5% against 91.5%), and about the same against `LogicAgent` (73.5% against 76.0%). The numbers are in
`experiment_runs/hint_check/results.json` and the Hint check in `docs/rl-agent.md`.

## Consequences

- `ModelCatalogue.coach_model()` picks the Coach's model: the `v3` entry, else the Shipped model when the
  v3 file is missing or has an outdated layout, else none, and the Coach falls back to its `LogicAgent`
  heuristic as before. The server never fails to start for a missing model.
- `SessionManager.coach_model_id` and `GameSession.coach_model_id` name the catalogue entry in use
  (`"v3"`, `"shipped"` or `None`), and `GET /api/health` reports it as `coach_model`. Code that depends on
  the Coach's model, such as grade thresholds, keys on this id.
- The Coach reuses the catalogue's loaded v3 model, so v3 is in memory once for the Coach, the evaluation
  bar and the RL Opponent.
- Move grades use the Coach's model too, so their ΔV now comes from v3's value function. The Coach
  validation found v3's ΔV grades weaker than v2's at separating won from lost matches, and the fixed
  thresholds −0.20 / −0.10 were set for v2, so the grading has to be set for the Coach's model.
- The Hinted proxy is `LogicAgent` plus Hints, not a human: the check shows the Hints are worth following
  for a player like it, not how much a human gains.
