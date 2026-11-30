# RL agent

Source document for the thesis method chapter. It describes the RL agent exactly as
the code implements it today, and it is a living document: every change to the
observation, actions, reward, network, hyperparameters or training setup updates
this file in the same PR (see [Change log](#change-log)).

Vocabulary follows [`CONTEXT.md`](../CONTEXT.md). Decisions: ADR-0002 (RL v2
architecture), ADR-0003 (environment first, frozen at **env-v1**), ADR-0004 (fixed
mirror deck), ADR-0005 (arena geometry reopened as **env-v1.1**).

## Status

| | |
|---|---|
| Documented layout | 279-dim observation (version 2), 53 actions (13 deploy zones) |
| Simulation | env-v1.1 (env-v1 plus the arena geometry of ADR-0005, below): 8-card Deck, air units and splash; crowns decide the match; double elixir from 2:00, overtime and a weakest-tower tiebreak. Playtested and signed off ([checklist](playtest-env-v1.md#env-v11-sign-off)); frozen, tagged `env-v1.1` |
| Trained model for this layout | the **v2 model**: run `full-seed0` of the final configuration, checkpoint at 601,524 steps, trained on env-v1.1; passes the Ship gate and is the **Shipped model**: the default web RL Opponent (`models/ppo_cr_best.zip`), and the Coach's model only when v3 is unavailable, see [Results](#v2-model). The player can also pick the self-play model and the v3 model, see [Model catalogue](#model-catalogue) |
| **v3 model** | v2 fine-tuned by self-play against Exploiters (ADR-0007); missed its target, so it is not the Shipped model. It is a Model catalogue entry and the Coach's model: the Coach's Hints and grades (ADR-0009, see [Hint check](#hint-check)) and the evaluation bar (ADR-0008) read it, see [Results](#v3-model) |
| **v1 model** | historical result only (13 actions); cannot run in env-v1, see [Results](#results) |

The observation and action layout above is the contract: the observation is pinned by
`tests/test_observation.py` and the actions by `tests/test_env_layout.py`, and any change
to either needs a new environment version.

## Agent at a glance

- **Algorithm:** MaskablePPO (`sb3-contrib`), PPO with invalid-action masking.
- **Learner:** player 0 (bottom half of the arena). The opponent plays player 1.
- **Training opponents:** a mix of the rule-based bot (`LogicAgent`), a noisy variant
  (ε-`LogicAgent`) and the random bot (`RandomAgent`), assigned per parallel env (see
  [Training setup](#training-setup)); a frozen policy can also be plugged in.
- **Decision rate:** the agent is asked only at **Decision points** (see
  [Decision points](#decision-points)); the simulation runs at 10 Hz (`TICK_DT = 0.1` s).
- **Episode:** one match, at most 3001 simulation ticks (180 s regulation + 120 s overtime),
  fewer agent steps.

Code: `src/cr_rl/game/board.py` (observation, actions, mask), `src/cr_rl/game/rewards.py` (reward),
`src/cr_rl/env/gym_env.py` (Gymnasium wrapper), `src/cr_rl/game/decisions.py`
(decision schedule), `src/cr_rl/training/train.py`
(training and evaluation), `src/cr_rl/agents/rl.py` (inference).

## Environment interface

`ClashRoyaleEnv` wraps `Board` as a Gymnasium environment with
`observation_space = Box(-1, 1, (279,), float32)` and `action_space = Discrete(53)`,
and exposes `action_masks()` for MaskablePPO.

One `step(action)` registers the action with the decision schedule and then simulates
ticks until the next Decision point or the end of the match. Every tick:

1. The opponent picks its action for player 1 (the rule-based bot submits its play
   through `set_pending_play` and returns noop). The opponent acts on every tick.
2. Player 0's action is applied (noop on the skipped ticks), then player 1's.
3. Elixir regenerates for both players (start 5, max 10, +1 per 2.8 s; twice as fast from 2:00 through overtime).
4. Combat runs for one tick.
5. Dead units are removed and the clock advances by 0.1 s.
6. End check: **terminated** when a king tower is destroyed (3 crowns for its
   destroyer). Otherwise nothing happens before 180 s; then also **terminated** as soon as the
   crowns differ (end of regulation, or the first crown of the up-to-120 s overtime), so the
   player with more crowns wins (a princess tower is 1 crown). Tied crowns at 180 s start
   overtime; if it ends without a crown, the player whose weakest standing tower has less
   HP loses and equal weakest towers are a draw. 1800 ticks of 0.1 s accumulate to just
   under 180.0 in floating point, so a regulation match lasts 1801 ticks. Every Match end is a
   termination, so `truncated` is always `False` and the value of a final state is 0 for PPO.

The returned reward is computed once per step, from the position at the start and at the
end of the step (see [Reward](#reward)). `reset()` also advances to the first Decision point.

### Decision points

The agent is asked for an action only at a **Decision point**: a tick where at least one
card play is legal and no noop hold is running. Ticks where only noop is legal advance
without asking. Choosing noop starts a hold of `k = 3` ticks (0.3 s, `NOOP_HOLD_TICKS`)
before the agent is asked again; `ClashRoyaleEnv(hold_ticks=...)` configures `k`, and
`k = 1` asks on every tick where a play is legal. Choosing a card play starts no hold.
The env therefore never returns a state where only noop is legal, except the terminal one.

`DecisionSchedule` (`src/cr_rl/game/decisions.py`) is the single component behind this
schedule. The env uses it for player 0 and the Session uses it for the RL opponent
(player 1), so the live policy plays at the timing it was trained with; the rule-based
bot is not gated. There is no switch to turn the schedule off. Coach Hints and move grades
are computed from the Board at any tick and are unaffected.

Because one step spans several ticks, `gamma` and `n_steps` below count agent steps,
not ticks.

When the match ends, `info["winner"]` holds the winner (0 or 1) or `None` for a draw;
it is `None` on every earlier step.

## Observation

A flat `float32` vector of `OBS_DIM = 279` features (observation version 2), built by
`Board.get_observation(player)`. Segment offsets are named constants in `board.py`
(`OBS_GLOBAL_FEATURES`, `OBS_TOWER_BASE`, `OBS_HAND_BASE`, `OBS_NEXT_BASE`, `OBS_PLAYS_BASE`,
`OBS_GRID_BASE`, `OBS_OVERTIME_INDEX`), pinned by `tests/test_observation.py`. Card identity is one-hot everywhere.
No `VecNormalize` is applied; every feature is already scaled to [-1, 1].

| Indices | Count | Feature | Encoding |
|---|---|---|---|
| 0 | 1 | Own elixir | `elixir / 10` |
| 1 | 1 | Enemy elixir | `elixir / 10` (visible, unlike the real game) |
| 2 | 1 | Elixir advantage | `(own − enemy elixir) / 10` |
| 3 | 1 | Match time | `min(1, time / 180)` (stays 1 during overtime; see overtime progress) |
| 4–6 | 3 | Own towers: left princess, right princess, king | `hp / max_hp`; 0 once destroyed |
| 7–9 | 3 | Enemy towers: left princess, right princess, king | `hp / max_hp`; 0 once destroyed |
| 10–41 | 32 | Hand: 4 slots × 8 cards | one-hot per slot |
| 42–49 | 8 | Next card | one-hot over the 8 Deck cards |
| 50–85 | 36 | Opponent's last 4 plays: 4 × (8 cards + none) | one-hot per play, oldest first |
| 86–277 | 192 | Unit grid: 2 owners × 2 lanes × 8 depth bins × 6 unit cards | see below |
| 278 | 1 | Overtime progress | `clip((time − 180) / 120, 0, 1)`: 0 throughout Regulation, 1 at the end of Overtime |

**Hand.** Slot `s` occupies indices `10 + 8·s … 17 + 8·s`; the hot index is the
card ID in Deck order: Knight 0, Giant 1, Hog Rider 2, Musketeer 3, Cannon 4,
Fireball 5, Arrows 6, Baby Dragon 7. The hand is always full (4 cards). Slots are
positional: playing the card in slot `s` shifts slots `s+1…3` down by one and the
drawn card lands in slot 3.

**Next card.** Indices `42 … 49` hold the one-hot of the visible next card, the card
drawn after the next play (the Cycle's queue head).

**Opponent's last plays.** The Board keeps each player's play history (`Board.play_history`,
every card played, spells included). The observation holds the opponent's last 4 plays as
four blocks of 9 (8 Deck cards plus "none"), oldest first; the latest play is always the last
block, and plays that have not happened yet read "none" in the leading blocks. The Cycle is
FIFO and the queue holds exactly 4 cards, so after the opponent's 4th play these four cards
are their queue: the other 4 Deck cards are their hand, and the oldest of the four is their
next card. The agent's own plays are not part of its observation.

**Unit grid.** Every living troop and building (towers excluded) adds to one cell, indexed
`[owner][lane][depth][unit card]` in row-major order, with `owner` 0 = own and 1 = enemy:

- *Lane:* 0 (left) when `x < 9`, 1 (right) otherwise, against the board's centre line.
- *Depth:* `min(7, floor(y / 4))` in the observer's view, so 8 bins of 4 rows each; the
  river (`y = 16`) lies on the edge between bins 3 and 4.
- *Unit card:* the 6 non-spell Deck cards in Deck order (Knight, Giant, Hog Rider,
  Musketeer, Cannon, Baby Dragon). Spells are not units and have no cells.
- *Value:* the summed `hp / max_hp` of the units in the cell, capped at 1, so one full-HP
  unit reads 1.0, a wounded one less, and two Knights in one cell read 1.0.

The grid does not reshuffle when units spawn or die: a unit always occupies the same
cell. Unit attack cooldown, deploy state, remaining Cannon lifetime and spell effects are
not observed.

**Player 1 view.** For `player = 1` the vector is built from player 1's perspective,
so a policy trained as player 0 can drive player 1: own elixir first, own towers
first, own hand, the opponent's plays, and depth measured in y mirrored only
(`y' = 32 − y`, x unchanged). This matches player 1's deploy zones (also mirrored in y
only) and its tower order (left princess first), so left stays left for both players and a
unit deployed at a zone appears in the same lane and depth of its owner's view
(`tests/test_board.py`, `TestMirroredObservation`).

## Actions

`NUM_ACTIONS = 53 = 1 + 4 hand slots × 13 deploy zones`.

| Action | Meaning |
|---|---|
| 0 | noop (always legal) |
| 1–52 | play the card in hand slot `s` at zone `z`, where `s, z = divmod(action − 1, 13)` |

So actions 1–13 are slot 0 at zones 0–12, actions 14–26 are slot 1, and so on. For
the agent each **deploy zone** is a placement point (ADR-0002), fixed except for the two
push zones; humans in the web client place at continuous coordinates. Player 0 coordinates; for player 1
the y coordinate is mirrored (`y → 32 − y`):

| Zone | Name | (x, y) | Accepts | Purpose |
|---|---|---|---|---|
| 0 | back-L | (7.5, 0.5) | troops | behind the king tower: slow buildup (a Giant push); walks to the left Bridge lane |
| 1 | back-R | (10.5, 0.5) | troops | walks to the right Bridge lane |
| 2 | mid-L | (3.5, 10.5) | troops, buildings | standard lane play, just in front of the princess tower |
| 3 | mid-R | (14.5, 10.5) | troops, buildings | |
| 4 | bridge-L | (3.5, 14.0) | troops, buildings | bridge pressure |
| 5 | bridge-R | (14.5, 14.0) | troops, buildings | |
| 6 | pull-L | (8.0, 11.0) | troops, buildings | **pull zone** for building-targeters |
| 7 | pull-R | (10.0, 11.0) | troops, buildings | |
| 8 | spell-tower-L | (3.5, 24.0) | spells | **spell zone** on the left enemy princess tower |
| 9 | spell-tower-R | (14.5, 24.0) | spells | right enemy princess tower |
| 10 | spell-king | (9.0, 29.0) | spells | enemy king tower |
| 11 | spell-push-L | state-dependent | spells | **push zone**: the best enemy cluster in the left lane, wherever it stands |
| 12 | spell-push-R | state-dependent | spells | the same in the right lane |

The push zones are the only zones whose target moves and whose legality depends on the
board (`tests/test_push_zones.py`). On the tick of the play a push zone aims at the
position of an enemy unit or building in its lane (lane by x against the centre line
x = 9, the same lane for both players) that scores highest. A candidate's score is
Σ min(spell damage, current HP) over every enemy unit and building inside the spell's
radius, plus min(Crown tower damage, HP) for each enemy princess tower inside it. Ties
go to the unit placed earliest, and the aim is clamped into the spell area. A push zone
is legal only while its lane holds at least one enemy unit or building: towers alone do
not unmask it, so finishing a tower stays on zones 8–10. Push zones accept spells only.

### Arena geometry (env-v1.1)

Pinned by `tests/test_arena_geometry.py` (ADR-0005):

- King towers are 4×4 (collision radius 2.0) at y = 3.0 (player 0) and y = 29.0
  (player 1), leaving one free tile behind them; their activation and targeting are
  unchanged.
- Troops and buildings may be deployed from `BACK_EDGE_MARGIN` = 0.5 tiles off the back
  edge to the river bank (player 0: y ≥ 0.5, player 1: y ≤ 31.5), so behind the king;
  spells reach the same 0.5 … 31.5 span. Humans and agents share these bounds, except for
  the pocket below.
- Pocket (ADR-0006, `tests/test_pocket_zone.py`): once an enemy princess tower is down, its
  destroyer may also deploy troops and buildings on the enemy side of that lane, 4 tiles
  deep from the bank and 9 wide. The server sends the rectangles in each snapshot
  (`pockets`). **Humans only**: the action mask and the 13 zones are unchanged, so agents
  never play there.
- Bridge lanes are at x = 3.5 and 14.5, in line with the princess towers, so the arena is
  mirror-symmetric about x = 9. A troop behind its king walks to the lane on its side of
  the centre line.

The zones are the ADR-0002 layout on these geometry constants: indices 0–12 are pinned
by `tests/test_board.py` (`TestDeployZones`). "Troops" are ground and air units; the back
zones refuse buildings because a Cannon behind the king would be wasted. No zone starts
a unit inside a tower, a Giant in a back zone included
(`tests/test_arena_geometry.py`). Spell-king follows the enemy king tower.

The pull-zone placement is derived in ADR-0002: a Cannon at pull-L is closer to an
enemy Hog Rider leaving the left bridge than the princess tower is, and the pull zones
sit symmetrically about x = 9, so both lanes have the same margin
(`tests/test_scenarios.py`, both lanes).

### Targeting

Pinned by `tests/test_target_lock.py`. A troop or tower that is attacking a target keeps it
until the target dies or leaves its range; a closer enemy appearing does not switch its
aim. A unit with no target, or one that just lost its target, picks the closest valid
enemy within sight range (towers: within range), ties going to the earlier unit on the
board. A unit still walking toward its target re-picks the closest each tick, so the lock
only forms once it is in range. The King tower activation rules are unchanged.

### Action masking

`Board.valid_action_mask(player)` returns a 53-element boolean mask. Noop is always
legal; play `(s, z)` is legal when the player can afford the card in slot `s` and
zone `z` accepts that card type (troops: zones 0–7, buildings: zones 2–7, spells: zones
8–12) and, for a push zone, its lane holds an enemy unit or building. With the Deck a
troop (Baby Dragon included) has 8 legal zones, the Cannon 6 and each of Fireball and
Arrows 3, or 5 with enemies in both lanes, so at most 33 of the 53 actions are legal at once.

The mask is applied during training (each env serves its own `action_masks()`), during
evaluation and in-game inference (`model.predict(..., action_masks=mask)`).
MaskablePPO sets the logits of masked actions to a large negative value before the
softmax, so they get zero probability, contribute nothing to the policy gradient, and
are excluded from the entropy. The agent therefore never spends samples on illegal
plays.

## Reward

Outcome-driven, with potential-based shaping (Ng et al. 1999). It is computed per
decision step by `cr_rl.game.rewards.step_reward`, from player 0's perspective:

```
r = λ_win   · outcome                              (last step only: win +1, loss −1, draw 0)
  + λ_crown · (γ·Φ_crown(s′) − Φ_crown(s))         Φ_crown = my Crowns − enemy Crowns
  + λ_hp    · (γ·Φ_hp(s′)    − Φ_hp(s))            Φ_hp = (my tower HP − enemy tower HP) / MAX_TOWER_HP_PER_PLAYER
```

with `MAX_TOWER_HP_PER_PLAYER = 2 × 3052 + 4824 = 10928` (one player's total tower HP).
`s` is the state at the Decision point where the step started and `s′` the state where
it ended, so a step spanning several ticks pays the net change.

- **Outcome.** Follows the match rules: more Crowns at the end of Regulation, the first
  Crown in Overtime, a king tower kill, then the Tiebreak (weakest standing tower); a
  draw is 0. The outcome is paid on the step that ends the match.
- **γ.** PPO's γ, applied per decision step. `ClashRoyaleEnv(gamma=...)` takes it;
  `train()` passes its own `gamma` on, default `DEFAULT_GAMMA = 0.995`.
- **Φ(terminal) = 0.** The last step therefore pays `−Φ(s)` of shaping on top of the
  outcome. With γ = 1 the shaping terms telescope to zero over a match (Φ at the start is
  0, as both players have full towers), so the undiscounted return equals the outcome and
  shaping cannot change the optimal policy.
- **Weights.** `RewardWeights(win=1.0, crown=0.2, hp=0.5)`, passed as
  `ClashRoyaleEnv(reward_weights=...)`. `crown = hp = 0` is the outcome-only reward of
  the no-shaping ablation; no code changes are needed.
- **Symmetry.** Every term is antisymmetric between the players, so player 0 and
  player 1 get negated rewards for the same transition.
- **Removed.** Troop trade value, the kill/loss delta and the elixir-leak penalty: the
  potentials already give a dense signal and those terms are not potential-based.
  Ablations are judged by win rate, not shaped return.

The Coach grades moves on this outcome scale; Key moments follow the evaluation bar's win chance
instead (see [Evaluation bar](#evaluation-bar)). The thresholds of both are in
[Coach thresholds](#coach-thresholds).

## Network architecture

`MlpPolicy` of MaskablePPO with `net_arch = dict(pi=[256, 256], vf=[256, 256])`:
separate policy and value networks with no shared layers, Tanh activations, and
orthogonal initialization (SB3 defaults).

```mermaid
flowchart LR
    obs["Observation<br/>279"] --> p1["Linear 279→256<br/>Tanh"]
    obs --> v1["Linear 279→256<br/>Tanh"]
    subgraph policy["Policy network (actor)"]
        p1 --> p2["Linear 256→256<br/>Tanh"] --> logits["Linear 256→53<br/>action logits"]
    end
    subgraph value["Value network (critic)"]
        v1 --> v2["Linear 256→256<br/>Tanh"] --> val["Linear 256→1<br/>V(s)"]
    end
    mask["Action mask<br/>53"] --> dist
    logits --> dist["Masked categorical<br/>π(a | s)"]
```

| Part | Parameters |
|---|---|
| Policy MLP (279→256→256) | 137,472 |
| Value MLP (279→256→256) | 137,472 |
| Action head (256→53) | 13,621 |
| Value head (256→1) | 257 |
| **Total** | **288,822** |

A flat MLP fits the problem size: the observation is small and fixed-length, and the
network is small enough to train on a laptop CPU (ADR-0002 keeps it for v2).
Separate networks keep the value loss from distorting the policy features, which
matters because the value target, the net tower damage, is noisy and mostly zero.

## PPO hyperparameters

Values are the defaults of `train()` in `src/cr_rl/training/train.py`; the v1 model
was trained with the same values.

| Parameter | Value | Rationale |
|---|---|---|
| `learning_rate` | 3e-4, constant | Standard Adam step size for PPO (SB3 default); the sweep tests 1e-4 and 1e-3. |
| `n_envs` | 12 | Twelve environments, one process each (`SubprocVecEnv`), use the 14-core CPU and decorrelate the samples in a rollout; the 8 / 2 / 2 opponent mix of phase 2 needs 12. |
| `n_steps` (per env) | `max(2048 // n_envs, 256)` = 256 | The floor of 256 steps per environment keeps each segment longer than the discount horizon (3072 transitions per rollout with 12 envs). |
| `batch_size` | 256 | 12 minibatches per epoch over the 3072-transition rollout (256 steps × 12 envs): enough gradient steps per rollout while each minibatch still spans several environments and game phases. |
| `n_epochs` | 10 | SB3 default. Simulation steps are the expensive part, so each rollout is reused for 10 passes; the clipped objective keeps that reuse from moving the policy too far. |
| `gamma` | 0.995 | Applied per decision step. A play pays off only when units reach a tower: a Giant from back-L walks about 15 s (150 ticks, roughly 50 steps while the agent holds noop for 3 ticks) to the enemy princess tower. γ = 0.995 gives an effective horizon of 1/(1−γ) = 200 steps and still weights that payoff by 0.995^50 ≈ 0.78; the 0.99 default would weight it by 0.99^50 ≈ 0.61, and the match outcome even less. |
| `gae_lambda` | 0.95 | SB3 default. Advantages still credit rewards some tens of decision steps after the action (λγ = 0.945 per step) while damping the variance of the return, which is dominated by the sparse match outcome. |
| `clip_range` | 0.2 | SB3 default. Limits each update to a ±20% change in action probabilities, which keeps the rare card-play actions from being suppressed by one bad rollout. |
| `ent_coef` | 0.02 | SB3 uses 0. Noop is legal on every tick and right most of the time, so without an entropy bonus the policy tends to collapse to waiting early; 0.02 keeps card plays explored. The sweep tests 0.005, 0.01 and 0.05. |
| `vf_coef` | 0.5 | SB3 default. With separate networks it only scales the value loss against the policy loss in the shared Adam step. |
| `max_grad_norm` | 0.5 | SB3 default. Clips the rare large gradients from steps where a tower falls and the reward spikes. |
| `net_arch` | pi [256, 256], vf [256, 256] | See [Network architecture](#network-architecture); the sweep tests 128 and 512 units. |
| `total_timesteps` | 1,000,000 | Decision steps, not ticks: about 5,000 to 38,000 matches, depending on how often the policy waits (26 steps per match for random plays, 210 when it waits 90% of the time); small enough that several variants fit a laptop budget. |
| `seed` | 42 | The run seed; every episode's seed is derived from it (see [Training setup](#training-setup)). |

## Training setup

`cr-rl-train` (`train()`):

- **Environments:** 12 `ClashRoyaleEnv`s in a `SubprocVecEnv`, one process each. Action
  masks come from the env's own `action_masks()`; there is no `ActionMasker` wrapper.
- **Training phases** (`cr_rl/training/phases.py`): the step budget is split into phases,
  each with its own Training opponents, assigned by env index and fixed within the phase.

  | Training phase | Steps | Training opponents (12 envs) |
  |---|---|---|
  | Warm-up | 0–20% | 12 `RandomAgent` |
  | Scripted mix | 20–60% | 8 `LogicAgent`, 2 ε-`LogicAgent`, 2 `RandomAgent` |
  | Self-play mix | 60–100% | 4 Past self, 6 `LogicAgent`, 1 ε-`LogicAgent`, 1 `RandomAgent` |

  `--layout` (`train(layout=...)`, one setting) selects the arrangement:
  `full` (the table), `no-curriculum` (no warm-up: scripted mix 0–60%, self-play mix
  60–100%) or `no-self-play` (warm-up 0–20%, scripted mix 20–100%); `PHASE_LAYOUTS` holds
  them. The two non-default layouts are the curriculum and self-play Ablation arms.
- **Past-self pool** (`cr_rl/training/self_play.py`): holds 3 Past selves, checkpoint files
  seeded at the start of the self-play phase from the last 3 selection checkpoints. To
  seed it, `train()` runs one extra selection round at the start of the self-play phase (the
  model at that point is evaluated first, so it is among them); that round appears in
  `selection.json` and in the curriculum metrics, and takes part in the final choice like any
  other. Every 100,000 steps counted from the start of the self-play phase, not from step 0
  (`POOL_UPDATE_INTERVAL`, `pool_interval`), the current model is a candidate: it saves
  itself to `models/pool/`, plays 50 matches (`ADMISSION_MATCHES`) against the pool, spread
  over the members in rotation, and replaces the oldest Past self only if it wins at least
  45% (`ADMISSION_WIN_RATE`; draws do not count). Past selves play deterministically as
  player 1 at Decision points. The 4 self-play envs take pool members in rotation and the
  envs are rebuilt after every check, each Past self loaded from its checkpoint file in the
  env's own process. The admission seeds derive from the run seed and the step
  (`admission_seeds()`), so the decisions follow from the run seed and the checkpoint files;
  they are logged to `models/pool.json`.
- **Checkpoint selection:** `SelectionCallback` (`cr_rl/training/selection.py`) plays the
  current policy deterministically vs `LogicAgent` on the 100 Selection seeds
  (`SELECTION_SEEDS`, `1_000_000 + i`, the same every round) every 50,000 steps
  (`SELECTION_INTERVAL`) and once on the final model. Each evaluated checkpoint is kept in
  `models/checkpoints/ppo_cr_<step>_steps.zip`; its win rate is logged with its 95% Wilson
  interval (`selection/win_rate` in TensorBoard) and the list of `CheckpointResult(step,
  wins, episodes, path)` is written to `models/selection.json` (`load_selection()`). The
  highest win rate becomes the run's model, a tie going to the later checkpoint
  (`select_checkpoint()`): it is copied to `models/best_model.zip` and, for the main run, to
  `models/ppo_cr_best.zip`, the path the game loads by default. Shaped reward plays no part.
  Selection seeds are never used for reported numbers. Across the runs of a configuration, a
  tie in selection win rate goes to the first run (`summarize_configuration()`).
- **Step granularity:** SB3's `learn` rounds each call up to whole rollouts (12 envs x 256
  steps = 3,072 steps), so phase boundaries and the 50,000 and 100,000 step cadences can
  overshoot by up to one rollout. The step recorded for a checkpoint or pool check is the
  actual `num_timesteps`.
- **Final model:** saved to `models/ppo_cr_final.zip`.
- **Logging:** TensorBoard in `models/tb/`.
  - `rollout/win_rate_vs_<opponent>`: player 0's win rate over the last 200 decisive
    matches (draws skipped) against each Training opponent type separately: `random`,
    `logic`, `logic-eps` and, once self-play exists, `past-self`. Each env reports its
    opponent in `info["opponent"]`. Logged once at least 5,000 env steps have passed since
    the previous log, so the cadence does not depend on `--n-envs`. A pooled rate would
    mix opponents of very different strength.
  - Update-stability checks: watch SB3's `train/approx_kl` and `train/clip_fraction`.
    Approximate KL that regularly exceeds about 0.02, or a clip fraction that stays
    well above 0.2, means the 10 epochs per rollout move the policy too far. No
    `target_kl` is set; the two metrics are only monitored, and `target_kl` or a lower
    learning rate is the remedy if they drift.
- **CLI:** `--timesteps`, `--n-envs`, `--seed`, `--lr`, `--layout`,
  `--resume`, and
  `--eval-only MODEL.zip --eval-episodes N`.

**Training opponents.** `ClashRoyaleEnv(opponent=...)` takes `"logic"`, `"logic-eps"`,
`"random"`, a frozen `MaskablePPO` policy, or any object with `choose_action(board,
player)` and `reset()`.

- *ε-`LogicAgent`* (`EpsilonLogicAgent`): at each tick it would act, with probability
  ε = 0.2 it plays a random legal action (noop included) instead of the rule-based
  choice. It draws from the Board's seeded RNG, so it is reproducible under a fixed
  seed but differs from `LogicAgent` and across seeds.
- *Frozen policy* (a Past self, see the Past-self pool above): a loaded `MaskablePPO` plays as
  player 1 through the fixed P1 view (observation mirrored in y only) and its action
  mask, and, like the Session RL opponent, is asked only at Decision points
  (`ScheduledAgent`).

**Seeding and determinism.** The simulation is deterministic given the board seed, which
shuffles both players' starting card order and seeds the Board RNG (ε-`LogicAgent`,
`RandomAgent`). An env built with a run seed gives every episode its own seed,
`derive_episode_seed(run_seed, env_index, episode)` (a `numpy.random.SeedSequence` of
the three, taken modulo `TRAINING_SEED_LIMIT`, 1,000,000; the admission-check seeds are drawn
below the same limit), so consecutive episodes see different openings and a whole run is
reproducible from its run seed. `reset(seed=...)` overrides it, which evaluation uses for
fixed seeds; `reset()` returns the episode's seed as `info["seed"]`. Envs built
later in a run continue the env indices of the earlier ones, so no seed is replayed.

**Experiments** (`src/cr_rl/experiments/`, results under `experiment_runs/`):

- `cr-rl-sweep`: one training run per configuration (`baseline`, `low_lr`,
  `high_lr`, `high_entropy`, `mid_entropy` (`ent_coef` 0.01), `low_entropy`, `gamma_99`, `big_net`, `small_net`), each
  evaluated vs the rule-based bot.

- `cr-rl-final` and `cr-rl-ablations`: the thesis run plans, see [Run plans](#run-plans).
- `cr-rl-v3`: the v3 plan (ADR-0007), see [v3 plan](#v3-plan).
- `cr-rl-results`: a read-only summary of the run plans' results, see [Run plans](#run-plans).
- `cr-rl-arrows --model M --frozen F`: the Arrows experiment (ADR-0007). Records every Report-seed decision of `M` whose
  top choice is Arrows on a tower (zone, time, both elixirs, probabilities, V(s), outcome), then replays the seeds
  with that play blocked against LogicAgent and the frozen model `F`; writes
  `experiment_runs/arrows/results.json` (committed: the v2 Shipped model with full-seed0's Final model as `F`).
- `cr-rl-eval-bar`: the Eval bar check, does the Critic advantage behind the Evaluation bar predict the winner and
  is its win chance calibrated; writes `experiment_runs/eval_bar/results.json` (committed), see
  [Eval bar check](#eval-bar-check).
- `cr-rl-hint-check`: the Hint check, does a `LogicAgent` that follows the Coach's Hints win more, with v2 or v3
  Hints; writes `experiment_runs/hint_check/results.json` (committed), see [Hint check](#hint-check).

No sweep results are committed yet.

### Evaluation

Every evaluation plays its matches through `play_matches()` (`cr_rl/training/matches.py`): a policy as player 0
against any Training opponent on an explicit seed list, returning each match's seed, winner, return and
length in decision steps. `wilson_interval()` gives the 95% Wilson interval of a win count.

`evaluate_model()` (`cr-rl-evaluate`, `cr-rl-train --eval-only`; the reported match length is
in agent steps) plays N matches as
player 0 vs the rule-based bot with the deterministic policy and seeds
`seed, seed + 1, …, seed + N − 1`, and reports wins, losses, draws, win rate, mean
return and mean match length.

Checkpoint selection during training uses `play_matches()` on the Selection seeds (see
[Training setup](#training-setup)).

**Seed sets** (`cr_rl/training/seeds.py`). Training episode and admission seeds are always below
`TRAINING_SEED_LIMIT` (1,000,000). Two fixed seed sets lie above it, disjoint from each other and
from the training seeds:

- *Selection seeds* (`SELECTION_SEEDS`, 100 seeds from 1,000,000) choose a run's checkpoint during
  training. They are never used for reported numbers.
- *Report seeds* (`REPORT_SEEDS`, 200 seeds, `2_000_000 + i`) produce every reported number
  and are never used in training or selection. The same 200 seeds are played against
  `LogicAgent` and against `RandomAgent`.

**Report evaluation** (`cr_rl/training/report.py`, `cr-rl-report RUN_DIR...`). `evaluate_report()`
plays a model deterministically on the Report seeds against both opponents and returns a
`ReportEvaluation`: a `ReportMetadata` (model, first seed and episode count, deterministic flag,
`ENV_VERSION`, `OBS_DIM`, `NUM_ACTIONS` and the training configuration if known, so every
number can be regenerated) and one `OpponentReport` per opponent (wins, losses, draws, win
rate with its 95% Wilson interval, mean return, mean match length in decision steps).

**Configurations and the Ship gate.** For the final configuration (3 training seeds),
`evaluate_configuration()` evaluates the checkpoint each run selected (`select_checkpoint()`)
and returns a `ConfigurationReport`: every run's `RunReport`, the per-opponent `Spread` (mean,
sample standard deviation, min, max) of the runs' win rates, and the shipped run. The shipped
run is the one with the best Selection win rate, never chosen by Report results. The *Ship
gate* passes when the lower bound of the 95% Wilson interval of the shipped run's win rate vs
`LogicAgent` on the Report seeds is above 50% (`ship_gate_passes()`); the verdict
(`ship_gate_passed`) is stated on that run alone. `save_configuration_report()` writes
`experiment_runs/report_evaluation/results.json`, whose `results` rows (one per run and
opponent) `cr-rl-stats` reads like the other experiment results. The v1 model is not part of
this comparison.

**Head-to-head** (`cr_rl/training/head_to_head.py`). `evaluate_head_to_head(model_a, model_b)`
compares two selected models directly, e.g. the full arm against the no-self-play arm, which a
win rate vs `LogicAgent` cannot do. Every Report seed is played twice, once with each model as
player 0 (the other plays as the frozen policy through the P1 view), 400 matches in total. The
`HeadToHead` result holds model A's `overall` report (wins, losses, draws, win rate with its 95%
Wilson interval; `opponent` names model B) and the split `as_player_0` and `as_player_1`, plus
the same `ReportMetadata` as the Report-seed evaluation. Matches played from B's side are
converted to A's: winner swapped, return negated (only approximately zero-sum, so do not rely on it). A model
against itself gives `wins == losses`, because both sides replay the same deterministic match.

### Run plans

Two commands run the thesis experiments end to end. Each trains its runs, evaluates every run's
selected checkpoint on the Report seeds (`evaluate_configuration()`), and writes one
`results.json` that `cr-rl-stats` reads: `results` holds a row per run and opponent (the
ablation file adds an `arm` field and a head-to-head row), next to the per-run `curriculum`
metrics and the full report. A run's `manifest.json` (arm, seed, steps, layout, reward weights,
environment version) becomes the `config` of its evaluation metadata. Runs are named
`<arm>-seed<N>`; a run that already has `ppo_cr_final.zip` is not trained again, so an
interrupted plan continues where it stopped. Both commands take `--timesteps`, `--n-envs`,
`--out` and `--report-episodes` (fewer Report seeds, for a quick check only; for example
`--timesteps 20000 --n-envs 2 --report-episodes 10`).

| Plan | Command | Runs | Output | Expected CPU time |
|---|---|---|---|---|
| Final configuration | `cr-rl-final` | `full` x 3 seeds x 1M steps | `experiment_runs/final_configuration/` | about 3.3 h |
| Ablations | `cr-rl-ablations` | 4 arms x 3 seeds x 500k steps | `experiment_runs/ablations/` | about 7 h |

The times are the 12-env estimate on the 14-core CPU (about 3M and 6M steps in total).

**Final configuration** (`cr_rl/experiments/final_configuration.py`). The `ConfigurationReport`
gives the shipped run and the Ship gate verdict. The *budget rule* (`budget_rule()` in
`cr_rl/experiments/curriculum.py`) compares the first run's final selection win rate with its
last round at or before 80% of the steps; a rise of more than 10 percentage points means the run
is still learning, and the output says to move all final runs to 3M steps
(`cr-rl-final --timesteps 3000000`, into a fresh `--out`). `budget_rule` in `results.json` holds
the two win rates, the rise and `extend`.

If the shipped run passes the Ship gate, `ship_run()` copies its selected checkpoint to
`models/ppo_cr_best.zip` (`run_final_configuration(ship_to=...)`), the model
the web game and the Coach load; a failing run leaves that file alone. `selected_vs_final()` then
plays each run's selected checkpoint against its own final model (`ppo_cr_final.zip`) head-to-head
on the Report seeds; `selected_vs_final` in `results.json` holds one head-to-head per run. It shows
what the steps after the selected checkpoint did, which a win rate vs `LogicAgent` cannot.

**Ablations** (`cr_rl/experiments/ablations.py`). `ARMS` (`cr_rl/experiments/arms.py`) defines
the four arms; each differs from `full` in exactly one setting, a test pins this:

| Ablation arm | Warm-up | Scripted mix | Self-play mix | Shaping |
|---|---|---|---|---|
| Full | 0-20% | 20-60% | 60-100% | on |
| No-shaping | 0-20% | 20-60% | 60-100% | off (`RewardWeights(crown=0, hp=0)`) |
| No-curriculum | none | 0-60% | 60-100% | on |
| No-self-play | 0-20% | 20-100% | none | on |

Each arm's `ConfigurationReport` is in `arms` (per-seed runs, the shipped run and the `Spread` of
the win rates per opponent). The plan then plays the shipped `full` run against the shipped
`no-self-play` run with `evaluate_head_to_head()` on the Report seeds, each seed from both sides
(`head_to_head`), and every `full` run against every `no-self-play` run the same way
(`head_to_head_matrix`, 3 × 3 pairs; the shipped pair is one of them), so the comparison does not
rest on one pair of models. Judge the head-to-head by wins, losses and the win rate with its interval; the `mean_return` of
a head-to-head is only approximately zero-sum and is not used.

**Curriculum metrics** (`curriculum_metrics()`), read from each run's `selection.json`
(`curriculum` in `results.json`, keyed by run):

- *jumpstart*: selection win rate of the first round at or after the end of the warm-up
  (20% of the steps; the no-curriculum arm is read at the same step);
- *steps to 50%*: the first round with a selection win rate of at least 50%, counted from step 0
  so the warm-up counts; `null` if the run never gets there;
- *report win rate*: the win rate vs `LogicAgent` on the Report seeds of the run's selected
  checkpoint.

Rounds happen every 50,000 steps and a round's step is the rollout end after it, so a metric is
resolved to about one selection interval. The ablations are judged by win rate, not shaped return.

**Reading the results** (`cr_rl/experiments/plan_results.py`). Read the plans' numbers with
`cr-rl-results`, not with ad-hoc reads of the JSON files. It reads `results.json` and each run's
`manifest.json` and `selection.json`, and loads no model and plays no match:

```bash
cr-rl-results                                   # every plan under experiment_runs/ with a results.json
cr-rl-results experiment_runs/ablations         # one plan
cr-rl-results experiment_runs/ablations --json  # the same summary as JSON, for agents
```

For each plan it prints, per run, the selected step and the Training phase that trained it, the
selection wins, the Report win rate with its 95% Wilson interval and the mean length vs each
Training opponent, and the shipped flag. Per arm, it prints the mean ± sd of the Report win rate vs
`LogicAgent` and the mean jumpstart and steps to 50% (`-` when a run never reached 50%). It also
prints the shipped head-to-head pair, the head-to-head matrix with each row's and column's mean,
`selected_vs_final`, and each run's selection curve (`step:wins`, `|` where a phase begins, `*` on
the selected round). The self-play phase starts with the selection round `train()` takes to seed
the Past-self pool. That round comes at the rollout end just past the planned 60% (601,524 in a
1M run), so it and any earlier round count as trained without self-play. When a run with a
self-play phase selected such a round, the command warns: "selected before self-play: the shipped
model has no self-play training" ("the selected model" for a run that was not shipped). The
warm-up's end is not marked by a round, so a round just past the planned 20% counts as the scripted
mix. Each run's `selection.json` and `manifest.json` are committed for the two thesis plans; for a
run without them (a local plan) the phase, curve and self-play check are unavailable, and the
command says so under Warnings.

### v3 plan

`cr-rl-v3` (`cr_rl/experiments/v3.py`) runs the whole v3 plan, see ADR-0007. For each training seed it
starts from `experiment_runs/final_configuration/full-seed<N>/ppo_cr_final.zip` and runs two generations:
an Exploiter against the current main agent (`exploiter<G>-seed<N>`, stops at a 70% rolling win rate or
300k steps), then a 500k-step fine-tune (`gen<G>-seed<N>`) with every Exploiter of that seed so far as a
permanent Past-self pool member. Fine-tunes save a checkpoint every 100k steps.

Then, per seed, the generation-2 checkpoints (the model the generation started from is left out) are scored
on the Selection seeds against the reference pool: LogicAgent, the v2 Shipped model and the 3 v2 Final
models (`reference_selection.json` in the run). The best average is the run's Selected model, which plays
the Report seeds vs LogicAgent and RandomAgent and head-to-head vs the v2 Shipped model. The run with the
best reference score is checked against the target: win rate vs LogicAgent of at least 90% and a
head-to-head win rate above 50%. Only then is its Selected model copied to `models/ppo_cr_best.zip`. The
Arrows experiment runs on that model against the v2 Shipped model (`arrows.json`). Everything lands in
`experiment_runs/v3/results.json`, which `cr-rl-results` reads (the `target` and the Exploiters' stop
records are shown there).

A rerun skips every Exploiter and fine-tune that already finished (only the evaluation is repeated).
Options: `--timesteps` (per generation), `--exploiter-steps`, `--seeds`, `--n-envs`, `--workers` (processes
scoring checkpoints), `--selection-episodes`, `--report-episodes`, `--v2-dir`, `--models-dir`, `--out`.

`cr-rl-v3 --smoke --out DIR` runs every step with tiny step and match counts (about 10 minutes, one seed)
on a copy of the Shipped model in `DIR/models`, so it never changes the real Shipped model or the Model
catalogue files; use it to check the pipeline before the long run.

## Model catalogue

The home screen lets the player choose which model plays the RL Opponent in a match vs RL. The
choices are the fixed **Model catalogue** in `cr_rl/server/model_catalogue.py`; a player picks an entry
by id, never a file. The Coach's Hints and grades and its evaluation bar always read the `v3` entry, whatever
is picked (ADR-0009, ADR-0008). Without the v3 file, or with one of an outdated layout, the Coach uses the
Shipped model, and without both its `LogicAgent` heuristic; the bar is hidden (see
[Evaluation bar](#evaluation-bar)). `GET /api/health` reports the Coach's entry as `coach_model` (`"v3"`,
`"shipped"` or `null`), and `GameSession.coach_model_id` holds the same id.

| id | File | Model |
|---|---|---|
| `shipped` (default) | `models/ppo_cr_best.zip` (follows `MODEL_PATH`) | the Shipped model: the v2 Shipped model, since v3 missed its target ([v3 model](#v3-model)) |
| `v2-shipped` | `models/ppo_cr_v2_shipped.zip` | the v2 Shipped model: full-seed0 at 601,524 steps, no self-play training |
| `v2-self-play` | `models/ppo_cr_self_play.zip` | full-seed0's final model at 1M steps, with 400k steps of self-play |
| `v3` | `models/ppo_cr_v3.zip` | the v3 Selected model: gen2-seed2 at 2,014,080 steps |

`GET /api/models` lists each entry's id, PL/EN label and description, and whether it is available;
it never returns a file path. `POST /api/sessions` takes an optional `model` id and returns the id that
plays. Every entry is loaded once when the server starts, so an entry is *available* when its file is
present and has the current layout. An unknown or unavailable id is rejected with 422. Only a request
without a `model`, whose Shipped model is unavailable, plays the rule-based `LogicAgent`.

**Adding a model:** put its file in `models/`, add a `CatalogueEntry` to `CATALOGUE` (stable id, PL/EN
label and description, file name) and bundle the file in the Docker image (see `DEPLOYMENT.md`).
`cr-rl-final` still writes only the Shipped model. `cr-rl-v3` first copies the current Shipped model to
`models/ppo_cr_v2_shipped.zip` (if that file is missing), so a shipped v3 model never replaces the only
copy of v2; to add it by hand: `cp models/ppo_cr_best.zip models/ppo_cr_v2_shipped.zip`.

The self-play model is a copy of the final model of run `full-seed0` of the final configuration
(1M steps, SHA-256 `38b6b575cf90b40deb7c5b7c3de31e0207b3a5137b71bc43882ad56a37d733a4`):

```bash
cp experiment_runs/final_configuration/full-seed0/ppo_cr_final.zip models/ppo_cr_self_play.zip
```

The v3 model is a copy of the v3 Selected model (SHA-256
`a4d39a2c77133ed6d53868f4c851f208ebdabd0f1f19801cad5961d4b22ae54d`):

```bash
cp experiment_runs/v3/gen2-seed2/checkpoints/ppo_cr_2014080_steps.zip models/ppo_cr_v3.zip
```

## Evaluation bar

The Coach panel's bar shows who is winning (ADR-0008). Every Hint (0.5 s) the server computes the
**Critic advantage** of player 0 with the v3 critic, whatever model the Coach uses:

A = V(s from the player's view) − V(s from the opponent's view), and the win chance p = σ(k · A),

with k = `EVAL_BAR_SLOPE` = 1.676 (`cr_rl/coach/eval_bar.py`), fitted by `cr-rl-eval-bar` on the
Selection seeds as a logistic regression without intercept, so A = 0 maps to 50%. A is antisymmetric:
swapping the players negates it. The Hint message carries `advantage` and `win_prob` next to `value`
(V(s) of the Coach's model, the model whose Placement advantage grades the moves).

The bar's fill is p, anchored at the middle (0.5 = empty, green above for the player, red below), with
no per-match rescaling; under it the panel shows A as a signed number like a chess engine (`+0.80`,
`−1.20`; a decimal comma in Polish). The server reuses the catalogue's loaded `v3` model. Without
`models/ppo_cr_v3.zip` the Hint has no bar fields, `GET /api/health` reports `eval_bar_available: false`
and the panel hides the bar. k belongs to the current v3 file; replacing it means refitting k.

**Key moments and the Match review follow the bar.** The server samples p every 0.5 s in every mode,
not only in Coach mode. A Key moment is a swing of p between two samples of at least `KEY_MOMENT_SWING`
= 0.115 (11.5 points of win chance, `cr_rl/coach/eval_bar.py`, measured in
[Coach thresholds](#coach-thresholds)); its note states the swing in points, e.g. "Position improved
(+18 pts)". Coach mode sends each Key moment live (`key_moment` with `swing` and `note`); every mode lists
the five largest in the Match review (`time`, `swing`, `win_prob`, `note`). The review's evaluation graph
plots the same samples (`evaluation`: `time`, `win_prob`) on a 0–100% axis with a dashed line at 50%,
and puts each move's dot on that line at the move's time. The moves' grades and Placement advantages
still come from the Coach's model (ADR-0010). Without the v3 model there are no samples: no Key moments, no graph (the review says the
graph needs the v3 model), and the panel hides its Key moments with the bar.

The bar used to stretch V(s) of the Coach's model between the lowest and highest value seen so far in
the match. Over 4,000 measured matches that bar predicted the winner barely better than chance and was
badly calibrated, and raw V(s) has no "0 = equal" point (a mean of +0.60 for v2 and −0.04 for v3 at
the first tick, and v2's V drifts down to about 0 by 3:00).

## Results

### v1 model (historical)

The **v1 model** was trained on the pre-env-v1 game (commit `de8d9f4`, June 2026)
with the hyperparameters above for about 1,000,000 steps (SB3 finishes the last
2048-step rollout, so roughly 1,001,472). It cannot run in env-v1 or in the
current 45-action layout (ADR-0003). It is kept as a historical result, not as a
comparison point for v2.

Differences from the current game and layout:

- 3 deploy zones per player, (3, 6), (9, 6) and (14, 6) for player 0, giving 13
  actions. There were no dedicated building or spell zones: `play_card` moved a
  building to y = 11 (5 tiles from the river) and cast a spell at the zone mirrored
  onto the enemy side, e.g. (3, 26).
- The mask filtered by elixir only: every zone was legal for any affordable card.
- Units walked L-shaped paths to the bridges; diagonal bridge-bank pathing came later
  (ADR-0001), which changed the dynamics the v1 model was trained on.
- The player 0 observation (153 features: the 6-card layout without a next card) and
  the reward were the same as then; the player 1 view was not mirrored yet.

Evaluation recorded in [`docs/thesis/ocena.ipynb`](thesis/ocena.ipynb): 30 matches as
player 0 vs the rule-based bot, seeds 0–29, deterministic policy.

| Agent | Wins | Losses | Draws | Win rate | Mean return | Mean length |
|---|---|---|---|---|---|---|
| v1 model, final weights (1M steps) | 21 | 9 | 0 | **70.0%** | 0.065 | 1801 |
| v1 model, eval-callback best (650k steps) | 2 | 28 | 0 | 6.7% | −0.201 | 1794 |
| `RLAgent` without weights (random legal action on 50% of ticks; not the random bot) | 14 | 16 | 0 | 46.7% | −0.056 | 1801 |
| Rule-based bot vs random bot (50 matches) | 50 | 0 | 0 | 100.0% | — | 1051 |

How to read the result:

- The final weights' mean length of 1801 is the maximum, so every one of its 30
  matches ran to the time limit: all 21 wins are total-tower-HP wins, none a
  king-tower win.
- `RLAgent` without weights, playing random legal actions, already wins 46.7% against
  the rule-based bot, so 70% is a moderate improvement over chance-level play, from a
  small sample (30 matches).
- The training-time win rate (`rollout/win_rate_vs_logic`) ended at 25.5% (peak
  28%). It measures the stochastic policy on the 8 fixed training seeds, while the 70%
  is the deterministic policy on 30 other seeds.
- The eval-callback "best" model performed far worse than the final weights because
  every one of its 50 evaluation episodes was the same match (see
  [Known limitations](#known-limitations)), so "best" was picked on a single match.

The model files currently in `models/` come from a later run on the same v1 layout
(2,000,896 steps, August 2026) that has no recorded evaluation. They are not the
weights behind the 70% result.

### v2 model

Trained on env-v1.1 (279-dim observation, 53 actions) with the code at `5b0a361`, 12 envs on the
14-core CPU, October 2026: the final configuration took 3 h 48 min and the ablations 10 h 30 min.
Every number below is on the 200 Report seeds with the deterministic policy and a 95% Wilson
interval; models were chosen on the Selection seeds only. Regenerate with `cr-rl-final` and
`cr-rl-ablations` (finished runs are not trained again; results land in
`experiment_runs/final_configuration/results.json` and `experiment_runs/ablations/results.json`,
which are committed with each run's `manifest.json` and `selection.json`; the checkpoints and the
rest of the runs stay local). `cr-rl-results` prints these numbers from the files.

**Final configuration** (`full`, 3 seeds x 1M steps). The budget rule did not trigger (selection win
rate 0.81 at 80% of the steps, 0.80 at the end), so the runs stay at 1M steps.

| Run | Selected step | Selection wins | vs `LogicAgent` | vs `RandomAgent` | Mean return / length vs logic |
|---|---|---|---|---|---|
| **full-seed0** (shipped) | 601,524 | 98/100 | **93.5%** [89.2, 96.2] | 92.5% [88.0, 95.4] | 0.851 / 28.4 |
| full-seed1 | 600,048 | 91/100 | 89.0% [83.9, 92.6] | 89.5% [84.5, 93.0] | 0.764 / 29.4 |
| full-seed2 | 601,524 | 87/100 | 80.5% [74.5, 85.4] | 95.5% [91.7, 97.6] | 0.602 / 37.5 |

Spread over the 3 runs: 87.7% ± 6.6% vs `LogicAgent` (80.5–93.5%), 92.5% ± 3.0% vs `RandomAgent`.
No match was drawn. **The shipped run passes the Ship gate** (lower bound 89.2% > 50%), so
`models/ppo_cr_best.zip` is its selected checkpoint and the web RL Opponent and the Coach use it.

**Self-play model** (full-seed0's 1M final model, `models/ppo_cr_self_play.zip`, in the
[Model catalogue](#model-catalogue)), same 200 Report seeds and deterministic policy, from
`evaluate_report()`:

| Model | vs `LogicAgent` | vs `RandomAgent` | Mean return / length vs logic | Head-to-head |
|---|---|---|---|---|
| Shipped model | 93.5% [89.2, 96.2] | 92.5% [88.0, 95.4] | 0.851 / 28.4 | 22.5% vs self-play |
| Self-play model | 78.0% [71.8, 83.2] | 94.0% [89.8, 96.5] | 0.552 / 29.7 | 77.5% vs shipped |

It wins less often against the rule-based bot but beats the Shipped model in 77.5% of head-to-head
matches (the table below).

**Selected checkpoint vs final model.** In all three runs selection picked the checkpoint at the
start of the self-play phase (about 600k steps): the selection win rate vs `LogicAgent` fell during
self-play, to 80, 69 and 75 at 1M steps. **The shipped model therefore had no self-play training.**
Played head-to-head against its own final model (400 matches, each Report seed from both sides), the
selected checkpoint loses clearly:

| Run | Selected checkpoint's win rate vs its 1M final model |
|---|---|
| full-seed0 | 22.5% [18.7, 26.8] |
| full-seed1 | 16.0% [12.7, 19.9] (2 draws) |
| full-seed2 | 24.8% [20.8, 29.2] |

The 400k self-play steps made each run much stronger against a learned opponent while lowering its
win rate vs `LogicAgent`. Checkpoint selection vs `LogicAgent` (ADR-0002) did what it was set up to
do, picking the model that beats the rule-based bot most often, and the protocol was not changed
after the fact; see [Known limitations](#known-limitations).

**Ablations** (3 seeds x 500k steps per arm). Win rate vs `LogicAgent` per run:

| Ablation arm | seed 0 | seed 1 | seed 2 | Mean ± sd | vs `RandomAgent`, mean | Selected steps |
|---|---|---|---|---|---|---|
| Full | 76.5% | 76.0% | 80.0% | 77.5% ± 2.2% | 95.8% | 450k, 400k, 501k |
| No-shaping | 75.5% | 81.5% | 83.0% | 80.0% ± 4.0% | 92.8% | 501k, 301k, 301k |
| No-curriculum | 84.5% | 74.5% | 86.5% | 81.8% ± 6.4% | 88.8% | 301k, 351k, 300k |
| No-self-play | 86.0% | 84.5% | 86.5% | 85.7% ± 1.0% | 90.0% | 500k, 500k, 501k |

Every run's interval half-width is about ±5–6 points. The self-play phase starts at 300k (60%);
a selected step at 301k is the round at its start.

Curriculum metrics: the arms with a warm-up reach a 50% selection win rate after 150k steps (one
no-shaping run 200k) with a jumpstart of 0.39–0.48; no-curriculum gets there after 50–100k with a
jumpstart of 0.63–0.78. The no-curriculum jumpstart is read after 100k steps vs `LogicAgent`, where the
other arms have only played `RandomAgent`, so it is not evidence for or against the curriculum.

**Full vs no-self-play head-to-head.** The shipped pair (full-seed1 vs no-self-play-seed2): full wins
**64.0%** [59.2, 68.6], 256/144/0, 60.5% as player 0 and 67.5% as player 1. Every `full` run against
every `no-self-play` run (`head_to_head_matrix`), win rate of the `full` run:

| | vs no-self-play-seed0 | vs no-self-play-seed1 | vs no-self-play-seed2 |
|---|---|---|---|
| full-seed0 | 84.3% [80.4, 87.5] | 78.0% [73.7, 81.8] | 70.8% [66.1, 75.0] |
| full-seed1 | 66.8% [62.0, 71.2] (1 draw) | 79.0% [74.7, 82.7] | 64.0% [59.2, 68.6] |
| full-seed2 | 77.8% [73.4, 81.6] | 76.2% [71.8, 80.2] | 72.5% [67.9, 76.6] |

Mean 74.4%; all 9 lower bounds are above 59%, and `full` wins from both sides in every pair.

How to read the result:

- **Self-play trades win rate vs `LogicAgent` for strength against learned opponents.** At 500k the
  no-self-play arm beats `LogicAgent` about 8 points more often than full (the per-seed ranges do not
  overlap), yet every full run beats every no-self-play run head-to-head, and each final run's 1M
  model beats its own pre-self-play checkpoint about 4 to 1.
- **No evidence that shaping or the curriculum helps** at 500k with 3 seeds: no-shaping (80.0%) and
  no-curriculum (81.8%) are within the seed spread of full (77.5%), and no-curriculum reaches 50%
  sooner. This is a null result, not evidence that they hurt. Selection also landed at the start of
  self-play in 2 no-shaping runs and 2 no-curriculum runs, so those models had less self-play than
  the full ones, which the win rate vs `LogicAgent` rewards.
- **The win rate vs one scripted bot partly measures specialisation against it.** The share of
  training steps against `LogicAgent` (full and no-shaping 47%, no-self-play 53%, no-curriculum 60%)
  tracks the arms' win rates. Within the full arm the Selection win rate does not predict
  head-to-head strength: full-seed1 (82/100, the shipped run of the arm) averages 69.9% against the
  no-self-play runs, full-seed0 (76/100) 77.7%. Within the no-self-play arm the two orders agree.

#### Coach thresholds

The Coach grades a move it would not play itself by its **Placement advantage** (ADR-0010): from copies
of the board, the move goes in as a pending play at its exact position, and so does the same card at the
aim of each of its legal zones; each copy plays 30 ticks (3 s, `PLACEMENT_ROLLOUT_TICKS`) with the player
waiting and a copy of the opponent acting, and the advantage is V(move) − mean V over the card's zones,
read with the Coach's model from the player's view. The zone with the highest V is the **Better
placement**, reported when it is not the move's own zone and beats the move. The server passes the
session's player 1 (`LogicAgent`, or the RL Opponent as a `ScheduledAgent` twin sharing the frozen
model); without an opponent a fresh `LogicAgent` acts. Grading costs 26.4 ms per move on one thread
(p95 39.8 ms; 247 moves of 15 Selection-seed matches against `LogicAgent`, `RandomAgent` and v3).

A move the policy would play itself is still *best*; otherwise it is a blunder at or below the blunder
threshold, an inaccuracy at or below the inaccuracy threshold, and good above both. `classify_grade()`
applies this rule to any `GradeThresholds(blunder, inaccuracy)`. Each Coach model has its own thresholds,
`PLACEMENT_THRESHOLDS` in `cr_rl/coach/evaluator.py`, keyed by Model catalogue id; v3 is the default:

| Coach model (catalogue id) | Blunder | Inaccuracy | Median Placement advantage |
|---|---|---|---|
| v3 (`v3`) | **−0.0616** | **−0.0129** | +0.044 |
| v2 Shipped model (`shipped`) | **−0.0703** | **−0.0189** | +0.024 |

**Where they come from.** They are the 0.10 and 0.25 quantiles of the Placement advantage over the
Noisy proxy's moves at ε = 0 (pure `LogicAgent` play) on the 100 Selection seeds against all four
opponents of the [Coach validation](#coach-validation) (400 matches, 6,771 moves): a blunder is as rare as
LogicAgent's worst 10% of placements. Calibration uses only Selection seeds, so the Report seeds that
measure the grades never set them. `cr-rl-coach-validate` computes them (`calibration` in its
`results.json`). The values were first computed from the replay of the same design that chose the signal
(see [Coach validation](#coach-validation)); the full run of the command with this code
(`experiment_runs/coach_validation/results.json`, 30 November 2026) gives the same thresholds.

**Earlier ΔV thresholds.** Before ADR-0010 the grade used ΔV = V(after the play and 3 passive ticks) −
V(before), with the hand-set v2 thresholds −0.20 / −0.10 (V is about 2 · P(win) − 1, so −0.20 is about
10 points of win chance). They came from `LogicAgent` against `LogicAgent`, seeds 0–49, 969 moves graded by
the v2 Shipped model (`models/stats/coach_validation.json`, kept as a historical record), where ΔV had p5
−0.275, p20 −0.127 and median −0.002. The 0.10 / 0.25 quantile rule was chosen because it reproduced them
on the validation design (v2 −0.205 / −0.096, v3 −0.144 / −0.040); the same rule now sets the
Placement-advantage thresholds. The policy-probability cutoffs `BLUNDER_PROB` / `INACCURACY_PROB` were
removed earlier: the v2 policy puts almost all its mass on one or two of 53 actions, so the median
`LogicAgent` move gets probability 0.002. Key moments used a ΔV threshold too, `KEY_MOMENT_DELTA_V` = 0.20;
they now follow the evaluation bar's win chance (see [Key-moment threshold](#key-moment-threshold) below).

**Command.** `cr-rl-coach-validate --workers 5` plays the whole design and writes
`experiment_runs/coach_validation/results.json` (committed) and `moves.jsonl` (every graded move with
its raw Placement advantage, whether it is the policy's own choice and its policy probability;
gitignored). Each worker holds both models; on a 15.4 GB laptop 12 workers ran out of memory. The defaults
are the full design; the flags exist for smaller or other runs:

| Flag | Default | Meaning |
|---|---|---|
| `--opponents` | `logic random v2 v3` | player 1: a bot name, a known model (`v2` = `models/ppo_cr_best.zip`, `v3` = `models/ppo_cr_v3.zip`) or `NAME=PATH` |
| `--coaches` | `v2 v3` | the models that grade every proxy move: a known model or `NAME=PATH` |
| `--calibration-seeds N` | 100 | the first N Selection seeds |
| `--report-seeds N` | 200 | the first N Report seeds |
| `--epsilons` | `0 0.25 0.5 0.75 1` | the proxy's noise levels |
| `--max-steps N` | none | cut each match after N ticks (smoke runs only) |
| `--bootstrap`, `--permutations` | 2000, 10000 | resamples for the intervals and the permutation test |
| `--workers` | 1 | worker processes; the results do not depend on it |
| `--output` | `experiment_runs/coach_validation` | output directory |

A smoke run, written outside the repo:
`cr-rl-coach-validate --calibration-seeds 3 --report-seeds 4 --epsilons 0 0.5 1 --output <scratch dir>`.

##### Key-moment threshold

`KEY_MOMENT_SWING` = 0.115 is a swing of the evaluation bar's win chance p = σ(1.676 · A) between two
Hints. It is set from the between-Hint swings |Δp| in the [Eval bar check](#eval-bar-check) traces
(`experiment_runs/eval_bar/traces.jsonl`, v3's A, only the samples on the 0.5 s Hint cadence, as the
server takes them). The rule: on a 0.005 grid, the threshold whose mean number of Key moments per match
over the 2,000 Selection matches is closest to the old 12.7. That is 0.115, with 12.0 per match (0.110
gives 13.0, 0.120 gives 11.1). On the 4,000 Report matches it gives 12.2 per match (median 11, p10 2,
p90 23); |Δp| there has median 0.005, p90 0.053, p95 0.090 and p99 0.201. Key moments per Report match,
new rule against the old one (v2's V, a swing of at least 0.20) on the same matches:

| Player 1 | `LogicAgent` | `RandomAgent` | v2 | v3 | All |
|---|---|---|---|---|---|
| Win chance, swing ≥ 0.115 | 15.8 | 15.7 | 7.8 | 9.6 | 12.2 |
| Old: v2's V, swing ≥ 0.20 | 16.4 | 16.0 | 23.3 | 21.2 | 19.2 |

The new rate barely depends on the proxy's noise (11.5 at ε = 0 to 12.5 at ε = 1). The old 12.7 was
measured with `LogicAgent` against `LogicAgent`; the same matchup here (ε = 0 against `LogicAgent`)
gives 12.8 with the old rule, so the traces reproduce it, and 15.6 with the new one. Over the whole
design the new rule flags fewer moments than the old, mostly against the RL opponents, where v2's V
swings most.

### v3 model

Fine-tuned from the three v2 Final models by `cr-rl-v3` (ADR-0007, [v3 plan](#v3-plan)) with the code at
`5d95548`, 12 envs on the laptop, 27–28 October 2026: about 8 h for training and evaluation together.
`experiment_runs/v3/results.json` and `arrows.json` are committed, with each run's `manifest.json`,
`selection.json` and `reference_selection.json`, each Exploiter's `exploiter.json` and the first Coach check
(`coach_validation.json`, superseded by [Coach validation](#coach-validation));
`cr-rl-results experiment_runs/v3` prints the summary. As for v2, models were chosen on the Selection seeds
only and every number below is on the 200 Report seeds with the deterministic policy and a 95% Wilson interval.

**The target was not met**, so the Shipped model is still the v2 Shipped model and v3 is a negative result
against the target. v3 is in the [Model catalogue](#model-catalogue) as `v3` (ADR-0007, Outcome). In
`results.json`, `shipped` (and the `shipped` column of `cr-rl-results`) names the run with the best selection
score, the one judged against the target; it was not copied to `models/ppo_cr_best.zip`.

| Run | Selected step | Selection score | vs `LogicAgent` | vs `RandomAgent` | Length vs logic | Head-to-head vs v2 Shipped |
|---|---|---|---|---|---|---|
| gen2-seed0 | 1,614,048 | 70.4% | 74.5% [68.0, 80.0] | 99.0% [96.4, 99.7] | 49.2 | 69.2% [64.6, 73.6] |
| gen2-seed1 | 2,025,540 | 70.6% | 65.5% [58.7, 71.7] | 99.0% [96.4, 99.7] | 40.2 | 71.8% [67.1, 75.9] |
| **gen2-seed2** (best selection score) | 2,014,080 | **73.8%** | **73.5%** [67.0, 79.1] | 96.0% [92.3, 98.0] | 35.7 | **78.0%** [73.7, 81.8] |

Spread over the 3 runs: 71.2% ± 4.9% vs `LogicAgent` (65.5–74.5%), 98.0% ± 1.7% vs `RandomAgent`. No match was
drawn. The best run wins its head-to-head from both sides (80.0% as player 0, 76.0% as player 1, 312/88/0) but
stays 16.5 points below the 90% target against `LogicAgent`. Generation 2 starts at 1,514,040 steps; gen2-seed0
selected its first generation-2 checkpoint and gen2-seed1 its Final model.

**Reference pool scores** of the Selected models (Selection seeds, 100 matches per opponent, as player 0):

| Model | `LogicAgent` | v2 Shipped | v2 Final seed0 | v2 Final seed1 | v2 Final seed2 | Selection score |
|---|---|---|---|---|---|---|
| v3 gen2-seed0 | 77% | 75% | 70% | 68% | 62% | 70.4% |
| v3 gen2-seed1 | 69% | 72% | 66% | 73% | 73% | 70.6% |
| v3 gen2-seed2 | 70% | 80% | 74% | 72% | 73% | 73.8% |
| v2 fallback full-seed0 (1,002,540) | 80% | 81% | 63% | 48% | 51% | 64.6% |
| v2 fallback full-seed1 (1,002,540) | 69% | 74% | 55% | 52% | 60% | 62.0% |
| v2 fallback full-seed2 (1,001,556) | 72% | 74% | 63% | 33% | 60% | 60.4% |

The **re-selected v2 fallback** (#75, `reference_selection.json` in each final-configuration run) picks a
checkpoint after self-play in every run and wins 78.0%, 71.5% and 77.0% against `LogicAgent` on the Report
seeds, so it misses the target too. Every v3 run has a higher selection score than every v2 fallback;
full-seed0's fallback is the self-play model already in the catalogue.

**Exploiters.** Only two of the six reached the 70% stop rule, both in generation 1; every generation-2
Exploiter ran to the 300k-step limit, at 42–59%. Against the v2 Final models, two of three Exploiters found
a weakness within 300k steps; against the generation-1 models, none did:

| Exploiter | Stopped by | Rolling win rate vs its target | Steps |
|---|---|---|---|
| exploiter1-seed0 | win rate | 70% | 132,396 |
| exploiter1-seed1 | win rate | 70% | 111,696 |
| exploiter1-seed2 | step limit | 58% | 300,000 |
| exploiter2-seed0 | step limit | 59% | 300,000 |
| exploiter2-seed1 | step limit | 42% | 300,000 |
| exploiter2-seed2 | step limit | 54% | 300,000 |

**Arrows before and after** (`cr-rl-arrows`, Report seeds vs `LogicAgent`; v2 in
`experiment_runs/arrows/results.json`, v3 in `experiment_runs/v3/arrows.json`). An Arrows play on a tower is
one aimed at a princess or king tower zone:

| | v2 Shipped model | v3 (gen2-seed2) |
|---|---|---|
| Arrows plays on a tower (per match) | 796 (3.98) | 724 (3.62) |
| Share of all Arrows plays aimed at a tower | 80.6% | 69.7% |
| Matches with such a play | 200 / 200 | 200 / 200 |
| Played at 3 elixir (as soon as affordable) | 99.6% | 93.9% |
| Median own / enemy elixir at the play | 3.0 / 7.7 | 3.0 / 6.4 |
| vs `LogicAgent`: allowed → blocked | 93.5% → 87.5% | 73.5% → 74.0% |
| vs a frozen model: allowed → blocked | 23.0% → 28.5% (v2 full-seed0 Final) | 80.0% → 79.0% (v2 Shipped) |

v3 kept the habit, slightly less often: it still sends Arrows at a tower about 3.6 times per match, nearly
always as soon as it has 3 elixir. Blocking the play no longer changes v3's win rate against either opponent,
so for v3 the habit neither wins nor loses matches.

**Coach check.** The Coach's Hints come from v3 (ADR-0009): a `LogicAgent` that follows every Hint wins 69.5%
with v3's Hints and 59.8% with v2's, see [Hint check](#hint-check). Its ΔV grades are weaker than v2's. In
[Coach validation](#coach-validation) its grades rank won
against lost matches of the same noise level and opponent correctly in only 43.9% [41.7, 46.3] of pairs with
its own calibrated thresholds (42.9% [40.7, 45.1] with the fixed v2 ones), against 72.1% [70.0, 74.1] for the
v2 Shipped model. v3's value function rates the typical proxy move as a gain (median ΔV +0.073 against −0.002
under v2). The first, 50-match check (`experiment_runs/v3/coach_validation.json`, `LogicAgent` against
`LogicAgent`) pointed the same way: pair accuracy 40.0% and correlation −0.17, against 66.1% and +0.28 for v2.

How to read the result:

- **v3 is the strongest model against learned opponents but far weaker than the v2 Shipped model against
  `LogicAgent`.** It beats the v2 Shipped model in 69–78% of head-to-head matches and every v2 Final model on
  the Selection seeds, yet loses about one match in four to the rule-based bot, about as often as the v2
  fallback. Training against Past selves and Exploiters, with only 2 of 12
  envs on `LogicAgent`, continued the trade-off the v2 self-play phase showed.
- **The target's two halves pull in opposite directions.** The only model that wins at least 90% against
  `LogicAgent`, the v2 Shipped model (no self-play training), loses about 3 in 4 head-to-head matches against
  models with self-play, and no model with self-play training wins more than 80% against `LogicAgent`.

### Coach validation

Do the Coach's move grades track how well a player plays? There are no human-labelled moves, so
`cr-rl-coach-validate` (`cr_rl/coach/validate.py`) builds a player of known quality. The **Noisy proxy**
(player 0) is `LogicAgent` whose every play is, with probability ε, replaced by a uniformly random legal
(card, zone) action; the timing of the plays is unchanged, and the noise has its own RNG, separate from the
Board's. Before each proxy move is applied, both Coach models, v2 (`models/ppo_cr_best.zip`) and v3
(`models/ppo_cr_v3.zip`), grade it. Player 1 is `LogicAgent`, `RandomAgent`, the v2 Shipped model or the v3
model (the frozen models play at Decision points, like the RL Opponent in a Session).

Design: thresholds are calibrated on the 100 Selection seeds at ε = 0 against all four opponents (400
matches, see [Coach thresholds](#coach-thresholds)); everything below is measured on the 200 Report seeds ×
ε ∈ {0, 0.25, 0.5, 0.75, 1} × 4 opponents, a full factorial of 4,000 matches with 79,860 graded moves.
A match's grade is the mean score of its moves (best 1.0, good 0.75, inaccuracy 0.4, blunder 0). Win rates
have a 95% Wilson interval; every other interval is a 95% bootstrap percentile interval (2,000 resamples,
matches resampled within each (ε, opponent) cell, seed 0). The ΔV tables in this part come from the run of
24 November 2026 (`--workers 12`, 7.5 minutes; its `results.json` is in commit 9f94dd2). The committed
`results.json` is now the Placement advantage run below; both record the models' SHA-256.

**Manipulation check.** More noise must make the proxy lose more, or the grades have nothing to track.
Win rate of the proxy (wins in brackets per opponent):

| ε | All opponents | vs `LogicAgent` | vs `RandomAgent` | vs v2 Shipped | vs v3 | Graded moves per match |
|---|---|---|---|---|---|---|
| 0 | 43.1% [39.7, 46.6] | 47.5% (95, 13 draws) | 87.0% (174) | 10.0% (20) | 28.0% (56) | 16.9 |
| 0.25 | 36.1% [32.9, 39.5] | 43.0% (86, 2 draws) | 72.0% (144) | 9.0% (18) | 20.5% (41) | 18.9 |
| 0.5 | 27.0% [24.0, 30.2] | 26.0% (52) | 68.0% (136) | 4.0% (8) | 10.0% (20) | 19.9 |
| 0.75 | 22.4% [19.6, 25.4] | 21.5% (43) | 55.0% (110) | 8.0% (16) | 5.0% (10) | 21.3 |
| 1 | 19.1% [16.5, 22.0] | 14.0% (28) | 51.5% (103) | 8.0% (16) | 3.0% (6) | 22.8 |

Each cell is 200 matches. The win rate falls at every step, pooled and against `LogicAgent`, `RandomAgent`
and v3; against the v2 Shipped model the proxy wins only 4–10% at every ε, so that column barely moves. 15 matches were drawn, leaving 3,985 decisive matches for the outcome metrics.

**Coach metrics** (Report matches; thresholds as blunder / inaccuracy):

| Coach | Thresholds | Stratified pair accuracy | Point-biserial r (pooled) | Spearman ρ (ε, match grade) | Move AUC, `LogicAgent` > random |
|---|---|---|---|---|---|
| v2 | fixed −0.20 / −0.10 | **72.1%** [70.0, 74.1] | +0.384 [0.358, 0.411] | −0.242 [−0.269, −0.215] | 0.504 [0.500, 0.508] |
| v2 | calibrated −0.205 / −0.096 | **72.2%** [70.0, 74.2] | +0.384 [0.358, 0.410] | −0.244 [−0.272, −0.218] | 0.504 [0.500, 0.508] |
| v3 | fixed −0.20 / −0.10 | 42.9% [40.7, 45.1] | −0.095 [−0.126, −0.064] | −0.230 [−0.257, −0.202] | 0.527 [0.524, 0.531] |
| v3 | calibrated −0.144 / −0.040 | 43.9% [41.7, 46.3] | −0.073 [−0.104, −0.042] | −0.224 [−0.251, −0.196] | 0.532 [0.527, 0.536] |

- *Stratified pair accuracy*: over every (won, lost) pair of matches with the same ε and the same opponent,
  the share where the won match has the higher match grade (ties count half). 50% is chance.
- *Point-biserial r*: correlation of match grade and win over all decisive matches, every ε and opponent
  pooled; Fisher z interval, permutation p = 0.0001 for all four rows (the smallest value 10,000 shuffles
  can give).
- *Spearman ρ*: rank correlation of ε and match grade (dose response).
- *Move AUC*: in matches with 0 < ε < 1 (23,582 `LogicAgent` and 24,507 random moves), the probability that
  a `LogicAgent` move gets a higher grade than a random move (ties half).

Mean match grade by ε with the calibrated thresholds: v2 0.634, 0.619, 0.607, 0.589, 0.592; v3 0.637,
0.631, 0.618, 0.603, 0.596 (intervals about ±0.005). Pair accuracy at ε = 0 alone, per opponent (fixed /
calibrated thresholds; decisive matches won / lost in brackets):

| Coach | vs `LogicAgent` (95 / 92) | vs `RandomAgent` (174 / 26) | vs v2 Shipped (20 / 180) | vs v3 (56 / 144) |
|---|---|---|---|---|
| v2 | 60.9% / 60.2% | 76.3% / 77.0% | 66.7% / 66.6% | 71.3% / 71.9% |
| v3 | 42.7% / 41.6% | 32.8% / 39.3% | 41.3% / 53.2% | 45.7% / 45.6% |

These cells have no interval, and one side of a cell can be small (26 proxy losses against `RandomAgent`,
20 proxy wins against v2), so read them as direction only.

**Known groups without thresholds.** The same move-level comparison on the raw signals, matches with
0 < ε < 1: ΔV gives an AUC of 0.496 [0.491, 0.501] for v2 and 0.531 [0.526, 0.536] for v3; the policy
probability of the played move 0.492 for v2 and 0.521 for v3. The policy's own choice (a *best* grade) is
4.6% of `LogicAgent` moves and 5.1% of random moves under v2, 6.4% and 5.0% under v3. (The policy
probability and the *best* shares are computed from `moves.jsonl`, not stored in `results.json`.)

How to read the result:

- **The v2 Coach's grades separate won from lost matches.** Within one noise level and one opponent, the
  match with the higher v2 grade is the won one in 72% of pairs, with the interval well above 50%, and the
  mean match grade falls as ε rises. The stratified pair accuracy is the claim. The pooled r of +0.38 is
  not: ε lowers both the grades and the win rate, so most of that correlation restates the manipulation
  check rather than showing that the grades read the match.
- **The v3 Coach's grades point the wrong way.** Its stratified pair accuracy is 43–44%, with the
  interval below 50%: the higher-graded match is more often the lost one. Calibrated thresholds do not fix
  this, because thresholds only move the grade boundaries; they cannot change how v3's ΔV orders the moves.
- **Grades track the state of the match, not the quality of a single move.** A `LogicAgent` move and a
  random move in the same matches get practically the same grades and ΔV (AUC 0.50 for v2, 0.53 for v3).
  Bad play leads to bad positions, and in a bad position every move is graded lower; that is what links
  match grade to ε and to the outcome.
- **This design cannot show much per-move skill anyway** (a rough estimate). Going from ε = 0 to ε = 1
  costs 24 points of win rate spread over about 19–23 graded moves per match, about 1–1.3 points of win
  chance per random move, or about 0.02–0.026 on the V scale. The ΔV of a single move has a standard
  deviation of about 0.20 (v2) and 0.21 (v3) on the Report moves, so the expected cost of one random move
  is about a tenth of the noise in its grade, and even an accurate per-move grader would reach only a low
  AUC here. The estimate assumes the cost is spread evenly over the moves.
- **ΔV no longer grades moves.** For ΔV, calibration reproduced the fixed v2 thresholds (−0.205 / −0.096)
  and moved none of v2's pooled metrics by more than 0.003, and v3's ΔV was no alternative. Because ΔV
  cannot tell a good move from a random one, the Coach now grades by the Placement advantage (below,
  ADR-0010), with v3, the model of its Hints ([Hint check](#hint-check), ADR-0009). The proxy is `LogicAgent` plus random noise, not a human, so the numbers bound what the
  grades can do for players like it; they are not a human-labelled benchmark.

**Placement advantage (ADR-0010).** The ΔV results above led to a replay of the same design with other
signals (all 4,400 matches; the opponent copied and acting in the look-ahead, the player waiting; horizons
0.3, 1, 3, 5 and 10 s; 300 bootstrap resamples). ΔV stays at a move AUC of 0.49–0.55 at every horizon.
Comparing the move with the card's other legal zones reads the move far better; v3's best horizon is 3 s
and 10 s its worst. Move AUC is on the raw signal (`LogicAgent` > random, 0 < ε < 1); pair accuracy and
Spearman ρ use grades with each model's calibrated thresholds:

| Coach | Signal | Move AUC | Stratified pair accuracy | Spearman ρ (ε, match grade) |
|---|---|---|---|---|
| v2 | ΔV, 0.3 s passive (the old grade) | 0.496 [0.491, 0.500] | 72.2% [70.1, 74.4] | −0.244 |
| v2 | Placement advantage, 3 s | 0.609 [0.604, 0.614] | 69.8% [67.7, 71.8] | −0.307 |
| v3 | ΔV, 0.3 s passive (the old grade) | 0.531 [0.526, 0.535] | 43.9% [41.7, 46.1] | −0.224 |
| v3 | Placement advantage, 0.3 s | 0.623 [0.617, 0.627] | 47.6% [45.3, 49.8] | −0.204 |
| v3 | Placement advantage, 1 s | 0.609 [0.604, 0.613] | 49.2% [46.9, 51.6] | −0.151 |
| v3 | **Placement advantage, 3 s (the grade)** | **0.661 [0.656, 0.666]** | 53.1% [50.8, 55.5] | **−0.428** |
| v3 | Placement advantage, 5 s | 0.610 [0.605, 0.614] | 53.5% [51.4, 55.9] | −0.207 |
| v3 | Placement advantage, 10 s | 0.555 [0.550, 0.561] | 54.6% [52.6, 56.7] | +0.082 |

- **The grade now reads the move.** With v3 a `LogicAgent` placement beats a random one in 66% of pairs,
  against 53% for ΔV, and the match grade falls most steeply with ε (ρ −0.43).
- **It no longer points the wrong way, but it does not predict the winner much.** v3's pair accuracy rises
  from 43.9% to 53.1%; the grade judges single placements, and the match outcome depends far more on the
  state of the match (see the per-move skill estimate above).
- **Longer look-aheads read the match's future, not the move**: they raise pair accuracy but lower move AUC.
- **It grades placement only.** Every zone in the comparison plays the same card at the same moment, so a
  wrong card or a play that should have waited is not judged; the Hint still shows the policy's own move.

The two 3 s rows are from `cr-rl-coach-validate` with this code (`results.json`, 2,000 resamples; 30
November 2026, `--workers 5`, 34 minutes); it reproduced the replay's values and the calibrated thresholds
exactly. The other rows come from the replay scripts. In that run the grades' point-biserial r is +0.373
[0.346, 0.400] for v2 and +0.106 [0.075, 0.136] for v3 (permutation p = 0.0001), and the grade AUC
(`LogicAgent` > random, with thresholds) is 0.544 for v2 and 0.588 for v3. v3's pair accuracy at ε = 0
per opponent: `LogicAgent` 55.9%, `RandomAgent` 67.0%, v2 46.6%, v3 44.7%.

### Eval bar check

Does the [Evaluation bar](#evaluation-bar) show who is winning, and is its win chance right?
`cr-rl-eval-bar` (`cr_rl/experiments/eval_bar_check.py`) plays the design of the
[Coach validation](#coach-validation) again (the Noisy proxy as player 0, ε ∈ {0, 0.25, 0.5, 0.75, 1}, player 1
`LogicAgent`, `RandomAgent`, the v2 Shipped model or v3, the same seeding, so the same matches) without
grading, and every 0.5 s (the Hint cadence) reads both Critics, v2 (`models/ppo_cr_best.zip`) and v3
(`models/ppo_cr_v3.zip`). Signals per Critic:

- *old bar*: V(s) from player 0's view, min-max stretched over the match so far, as the panel showed it
  before ADR-0008;
- *raw V0*: V(s) from player 0's view;
- *A*: the Critic advantage, computed by `advantage()` in `cr_rl/coach/eval_bar.py`, the server's function.

Two Critic-free baselines sit next to them: the *tower-HP difference* (player 0 − player 1) and *crowns, then
HP* (the crown difference first, the tower-HP difference as the tiebreak).

**Command.** `cr-rl-eval-bar --workers 12` plays the 100 Selection seeds (2,000 matches, used only to fit
the map) and the 200 Report seeds (4,000 matches, every number below), runs the two symmetry checks, and
writes `experiment_runs/eval_bar/results.json` (committed: settings, seed ranges, both models' SHA-256 and
every number below), `traces.jsonl` (every match's samples, local) and the thesis figures in `figures/`
(PDF and PNG, local). `cr-rl-eval-bar --plots-only` redraws the figures from `results.json` alone. A smoke
run: `cr-rl-eval-bar --selection-seeds 2 --report-seeds 3 --epsilons 0 --lane-flip-matches 1 --output
<scratch dir>`. Run with `--workers 12` on the laptop, 29 November 2026, in 14.4 minutes.

Intervals are 95% bootstrap percentile intervals as in the Coach validation (2,000 resamples, matches
resampled within each (ε, opponent) cell, seed 0). A checkpoint t uses the decisive Report matches still
running at t (15 of the 4,000 are draws); *end* is each match's last sample. The matches are those of the
Coach validation, so its manipulation check applies: the proxy wins 1,182 of them (29.6%), fewer as ε rises.

**Who is winning.** Stratified pair accuracy: over every (won, lost) pair of matches with the same ε and
opponent, the share where the won match has the higher signal at time t (ties half; 50% is chance):

| t | Matches | Old bar v2 | Raw V0 v2 | A v2 | Old bar v3 | Raw V0 v3 | A v3 | Tower HP | Crowns, then HP |
|---|---|---|---|---|---|---|---|---|---|
| 15 s | 3,985 | 50.5% | 51.2% | **54.2%** [51.9, 56.6] | 52.1% | 54.1% | **55.5%** [53.2, 57.8] | 51.9% | 51.9% |
| 30 s | 3,985 | 52.7% | 54.5% | **58.4%** [56.1, 60.6] | 57.6% | 60.2% | **61.3%** [59.2, 63.5] | 55.6% | 55.5% |
| 60 s | 3,980 | 55.9% | 62.3% | 69.2% [67.2, 71.4] | 63.1% | 69.0% | 71.0% [69.1, 73.2] | 69.9% | 70.1% |
| 120 s | 3,846 | 58.9% | 71.7% | 78.5% [76.5, 80.5] | 69.1% | 76.9% | 79.9% [77.9, 81.7] | 80.4% | 82.0% |
| 180 s | 2,992 | 66.6% | 83.9% | 88.2% [86.5, 89.8] | 71.5% | 84.9% | 87.7% [86.0, 89.4] | 90.8% | 96.4% |
| 210 s | 467 | 58.9% | 65.9% | 69.6% [62.9, 75.9] | 70.5% | 71.0% | 73.1% [67.1, 78.9] | 64.2% | 64.2% |
| end | 3,985 | 69.6% | 90.9% | 93.9% [92.7, 95.1] | 80.2% | 93.4% | 94.7% [93.5, 95.8] | 97.6% | 100.0% |

Paired differences in points (bootstrap of the difference), at 60 s / 120 s / end: A minus the old bar
v2 +13.4 / +19.6 / +24.4, v3 +7.9 / +10.8 / +14.5; A minus raw V0 v2 +6.9 / +6.8 / +3.0, v3 +2.0 / +3.0 /
+1.2; all with intervals above 0. A minus tower HP: v2 −0.7 [−3.2, +1.9] / −1.9 [−3.7, −0.1] / −3.7, v3 +1.1
[−0.9, +3.2] / −0.5 [−2.2, +1.2] / −3.0. A v3 minus A v2: +1.8 [−0.2, +3.9] / +1.4 [−0.3, +3.1] / +0.8
[−0.3, +1.7]. Checkpoints 240 s and 270 s (255 and 136 matches) are in `results.json` only.

**What A adds to the towers (increment test).** At each checkpoint a logistic regression predicts the win
from the (ε, opponent) cell, the tower-HP difference and the crown difference (baseline), or from the same
plus raw V0 or A; 5 folds by seed (seed mod 5), out-of-fold scores ranked within cells. Gain in pair
accuracy over the baseline, in points:

| t | Baseline | + raw V0 v2 | + A v2 | + raw V0 v3 | + A v3 | A over raw V0, v2 | A over raw V0, v3 |
|---|---|---|---|---|---|---|---|
| 30 s | 50.3% | +2.5 [+0.9, +4.0] | +6.3 [+4.1, +8.4] | +6.8 [+4.5, +9.0] | +8.7 [+6.4, +11.0] | +3.8 | +2.0 |
| 60 s | 68.6% | +1.4 [+0.6, +2.3] | +3.7 [+2.4, +5.1] | +2.7 [+1.5, +3.9] | +3.8 [+2.5, +5.1] | +2.3 | +1.1 |
| 90 s | 75.8% | +0.6 [+0.1, +1.2] | +1.8 [+1.0, +2.8] | +1.1 [+0.4, +1.9] | +1.4 [+0.6, +2.1] | +1.2 | +0.2 [−0.2, +0.7] |
| 120 s | 81.3% | +1.1 [+0.6, +1.6] | +2.1 [+1.4, +2.8] | +1.4 [+0.8, +2.0] | +1.9 [+1.2, +2.6] | +1.0 | +0.5 |
| 150 s | 87.8% | +1.5 [+0.9, +2.1] | +2.6 [+1.9, +3.4] | +1.6 [+1.0, +2.2] | +2.7 [+2.0, +3.4] | +1.1 | +1.1 |
| 180 s | 95.5% | +1.3 [+0.8, +1.9] | +1.7 [+1.1, +2.2] | +0.7 [+0.3, +1.2] | +1.2 [+0.6, +1.7] | +0.4 | +0.4 |

Every gain of A has its interval above 0; so has every "A over raw V0" gain except v3 at 90 s.

**Map and calibration.** Each map is a logistic regression (Newton-Raphson, ridge 10⁻³) fitted on the
Selection matches, a sample every 5 s of the 1,989 decisive ones (71,490 samples, 30.6% from won matches), and
measured on the Report checkpoints 15–270 s of the 3,985 decisive Report matches (27,154 samples). ECE is the
expected calibration error over 10 equal-width bins; the Brier score of always predicting the base rate is
0.209:

| Map | Fitted | Brier | ECE | Log loss |
|---|---|---|---|---|
| σ(k·A), v3 (**the bar**) | k = 1.676 | 0.1715 [0.1681, 0.1752] | 0.072 [0.061, 0.082] | 0.517 |
| σ(k·A), v2 | k = 1.910 | 0.1893 [0.1862, 0.1923] | 0.149 [0.139, 0.160] | 0.558 |
| σ(b + k·A), v3 | b = −0.417, k = 1.506 | 0.1650 [0.1611, 0.1692] | 0.012 [0.009, 0.020] | 0.500 |
| σ(b + k·A), v2 | b = −0.824, k = 1.904 | 0.1633 [0.1591, 0.1678] | 0.015 [0.013, 0.022] | 0.497 |
| σ(b + b_t·τ + (k + k_t·τ)·A), v3, τ = min(t, 270 s) / 180 s | 4 coefficients | 0.1601 | 0.012 | 0.488 |
| σ(b + k·V0), raw V0 v3 | b = −0.831, k = 2.280 | 0.1697 | 0.014 | 0.511 |
| σ(k·HP / 10,000), tower HP | k = 6.214 | 0.1858 | 0.139 | 0.544 |
| old bar v2, read as a probability | none | 0.2799 [0.2761, 0.2839] | 0.208 | 1.199 |
| old bar v3, read as a probability | none | 0.2652 [0.2612, 0.2691] | 0.223 | 1.146 |
| base rate of the Selection matches | p = 0.306 | 0.2092 | 0.008 | 0.609 |

**Start, antisymmetry and lane flip.** On the fresh board A is +0.001 (v2) and +0.000 (v3) on average (sd
0.16 and 0.24), one value per seed whatever ε and the opponent, and exactly 0 when player 1's hand and
queue are set to player 0's; raw V0 there is +0.595 (v2) and −0.040 (v3). Over the first 5 s A averages
+0.009 (v2) and −0.154 (v3), raw V0 +0.637 and −0.102. On 31 boards of 4 Report matches with the players'
roles swapped (owners, y, hands, queues, elixir and play history exchanged), player 0's observation equals
player 1's of the original exactly, and A(swapped) + A = 0 exactly for both Critics. Mirroring the board in x
(troops to the other lane, princess towers' HP exchanged) changes A by 0.32 (v2) and 0.36 (v3) on average
(95th percentile 0.95 and 1.00) on 357 boards of 20 random Report matches, against a standard deviation of A
of 0.72 and 0.80 on the same boards.

How to read the result:

- **The old bar barely told who was winning.** Its pair accuracy up to 3:00 is 50–67% for v2, below
  tower HP at every checkpoint from 30 s, and 52–74% for v3; read as a probability it is worse than always
  saying "31%" (Brier 0.28 and 0.27 against 0.21). Stretching V(s) between the match's lowest and highest value throws away its
  level; raw V0 already does better.
- **A is the best Critic signal.** It is above raw V0 of the same Critic at every checkpoint and, from
  60 s on, above the old bar by 8–24 points. v3's A is ahead of v2's early in the match (61.3% against 58.4% at 30 s), but the
  difference has its interval across 0 from 60 s on; v3 is the bar's Critic because its σ(k·A) is the
  better calibrated (ECE 0.072 against 0.149).
- **A tracks the towers and adds to them.** At 15 and 30 s A is 2–6 points ahead of the tower-HP
  difference; from 60 s to 2:00 it is within 2 points of it; from 3:00 on tower HP is 3–4 points ahead, and the crown count more, since crowns decide the
  match. Yet the increment test shows A carries information the towers do not: +6 to +9 points
  at 30 s, when the towers are still nearly full, and 1–4 points later. The bar is useful earliest, when
  tower HP says least.
- **The bar's 50% is "equal", not "a coin flip for this player".** The map has no intercept so that A = 0
  shows the middle of the bar. The proxy wins only about 30% of these matches, so σ(k·A) predicts the proxy's
  win too often (ECE 0.072); an intercept would fix that (ECE 0.012), but then an equal position would show
  40%. The bar keeps the symmetric map; the calibration numbers hold for this proxy, not for every player.
- **A is antisymmetric and starts at 0; raw V is neither.** That is what makes it a bar: raw V0 starts at
  +0.6 for v2 and around −0.1 for v3. v3's A dips to about −0.15 in the first seconds (it reacts to the
  opening plays), so the bar is not exactly at the middle during the first 5 s.

Limits: the proxy is `LogicAgent` plus random noise, not a human, and its opponents are bots and the two
models; the calibration is that of this population (base rate 31%). The Critics are not left-right
symmetric, so A depends on the observation convention (the P1 view mirrors y only); the bar uses the
convention the models were trained with. k belongs to the current `models/ppo_cr_v3.zip`; another v3 file
needs a new fit. The overtime checkpoints rest on few matches (467 at 210 s).

### Hint check

Is a Hint worth following, and are v3's Hints better than v2's? `cr-rl-hint-check`
(`cr_rl/experiments/hint_check.py`) plays a **Hinted proxy** (player 0): `LogicAgent` whose every play is,
with probability p, replaced by the Coach's Hint, the Coach model's most likely legal card play. Noop is
excluded because the timing stays LogicAgent's, as in the Noisy proxy, so at p = 0 the proxy is exactly the
[Coach validation](#coach-validation)'s ε = 0 match. The follow draws have their own RNG (`{seed}/hint/{p}`),
the same for both Coach models, so at one p both are followed at the same plays. Player 1 is `LogicAgent`,
`RandomAgent`, the v2 Shipped model or v3, played as in the Coach validation.

Design: the 200 Report seeds × 4 opponents at p = 0 (800 matches, the shared baseline), plus 200 × 4 × 2 Coach
models (v2 `models/ppo_cr_best.zip`, v3 `models/ppo_cr_v3.zip`) × p ∈ {0.25, 0.5, 0.75, 1}, 7,200 matches.
Win rates have a 95% Wilson interval. The paired change is the mean over seeds of each seed's mean win change
against its own p = 0 matches, with a 95% bootstrap percentile interval over seeds (2,000 resamples, seed 0).

**Command.** `cr-rl-hint-check --workers 6` writes `experiment_runs/hint_check/results.json` (committed:
settings, both models' SHA-256, every number below and one row per match). A smoke run: `cr-rl-hint-check
--report-seeds 3 --levels 1 --opponents logic random --output <scratch dir>`. Run with `--workers 3` on the
laptop, 30 November 2026, in 9 minutes.

**Win rate over all opponents** (each cell 800 matches; the last column is the Noisy proxy at ε = p from the
Coach validation, random plays at the same rate):

| p | v2 Hints | paired change | v3 Hints | paired change | random plays |
|---|---|---|---|---|---|
| 0 | 43.1% [39.7, 46.6] | | 43.1% [39.7, 46.6] | | 43.1% |
| 0.25 | 39.9% [36.5, 43.3] | −3.2 [−7.1, +0.4] | 42.4% [39.0, 45.8] | −0.8 [−4.5, +3.0] | 36.1% |
| 0.5 | 42.1% [38.7, 45.6] | −1.0 [−4.6, +2.8] | 42.4% [39.0, 45.8] | −0.8 [−4.8, +3.1] | 27.0% |
| 0.75 | 51.5% [48.0, 54.9] | +8.4 [+4.2, +12.4] | 52.4% [48.9, 55.8] | +9.2 [+5.1, +13.6] | 22.4% |
| 1 | 59.8% [56.3, 63.1] | +16.6 [+12.2, +20.9] | 69.5% [66.2, 72.6] | +26.4 [+22.0, +30.6] | 19.1% |

**Per opponent at p = 1** (200 matches each; p = 0 in brackets): v2 Hints win 76.0% against `LogicAgent`
(47.5%), 91.5% against `RandomAgent` (87.0%), 36.5% against v2 (10.0%) and 35.0% against v3 (28.0%); v3 Hints
win 73.5%, 97.5%, 58.0% and 49.0%.

Of the followed Hints, 18–27% were LogicAgent's own card and 3–7% its own move (card and zone), so following
a Hint nearly always changes the play.

How to read the result:

- **Following the Hints wins; replacing plays at random loses.** At p = 1 the proxy wins 16.6 (v2) and 26.4
  (v3) points more than `LogicAgent` alone, while random replacements at the same rate cost 24 points.
- **Following a few Hints does not help.** At p ≤ 0.5 neither model's paired change differs from 0: mixing a
  few Hints into `LogicAgent`'s plan gains nothing. The gain appears at p = 0.75 and grows to p = 1.
- **v3's Hints are better than v2's**, and the Coach uses them (ADR-0009). At p = 1 the Wilson intervals do not
  overlap (69.5% [66.2, 72.6] against 59.8% [56.3, 63.1]); v3's Hints win more against both learned models and
  `RandomAgent` and about as often against `LogicAgent` (73.5% against 76.0%).
- Limits: the proxy is `LogicAgent` plus Hints, not a human, and it plays the Hint at LogicAgent's timing; the
  live Coach can also suggest waiting (noop), which this check does not follow.

## Known limitations

Facts about the current code and the v2 results that limit what they show:

- **No pocket for agents.** After an enemy princess tower falls, humans can deploy in a
  4 × 9 pocket on that side (ADR-0006); agents and the rule-based bot cannot, because the
  action layout has no zone there.
- **Partial observation.** No unit cooldown or deploy state, and opponent elixir is
  visible. The opponent's hand is unknown until its 4th play (then it follows from the
  last 4 plays).
- **Selection against one scripted bot.** Checkpoints are selected, and the Ship gate is judged,
  by win rate vs `LogicAgent`. That rewards specialising against it: the arms' win rates track
  their share of training steps against `LogicAgent`, the Selection win rate does not predict
  head-to-head strength within the full arm, and in the final configuration selection kept the
  checkpoint from the start of the self-play phase in all three runs, so the shipped model loses
  about 3 in 4 matches against its own 1M final model (see [Results](#v2-model)). v3 selects by a
  Reference pool of learned models and `LogicAgent` (ADR-0007), but its target still asks for about
  90% against `LogicAgent`, which no model with self-play training reaches (see [v3 model](#v3-model)).
- **The Coach's grades depend on its model's value function.** The thresholds −0.20 / −0.10 are tuned to the
  v2 Shipped model; graded by v3, now the Coach's model for its Hints, won matches rank below lost ones more
  often than not, with or without calibrated thresholds (see [Coach validation](#coach-validation)). Better
  Hints ([Hint check](#hint-check)) do not make better ΔV grades.
- **Move grades reflect the position more than the move.** In the Coach validation, `LogicAgent` moves
  and random moves get the same grades (AUC about 0.50); the grades separate won from lost matches, not
  good from bad single moves.
- **No human evaluation.** Every reported number is against scripted bots or other models; the
  Coach's grades are checked on the Noisy proxy (a noisy `LogicAgent`), not on human-labelled moves.

## Change log

| Date | Change |
|---|---|
| 2026-10-17 | First version: documents the 45-action / 11-zone layout and records the v1 model as a historical result. |
| 2026-10-17 | Card stats moved to `card_stats.json` at tournament standard (level 11); tower HP, and so `MAX_TOWER_HP_PER_PLAYER`, changed from 15880 to 10928. |
| 2026-10-17 | Deck of 8 (Knight, Giant, Hog Rider, Musketeer, Cannon, Fireball, Arrows, Baby Dragon) with air units and splash (#19): `OBS_DIM` 153 → 169 (hand one-hot 4×8, new next-card one-hot, card IDs in Deck order), action space unchanged at 45. v1 and 153-dim checkpoints are ignored at load. |
| 2026-10-17 | The win rule counts crowns instead of comparing total tower HP at the time limit; the reward is unchanged. |
| 2026-10-17 | env-v1 playtest ([checklist](playtest-env-v1.md)): troops and buildings can no longer be placed in the river water (the deploy region ends at the bank, `RIVER_Y ∓ 1.2`); the 11 deploy zones, the 45 actions and the 169-dim observation are unchanged and pinned by `tests/test_env_layout.py`. |
| 2026-10-21 | env-v1.1 arena geometry (ADR-0005, #35): king towers move to y = 3.0 / 29.0, deploy and spell areas reach y = 0.5 / 31.5, bridge lanes move to x = 3.5 / 14.5; the spell-king zone follows the king to (9.0, 29.0). Zone count, actions and observation are unchanged. |
| 2026-10-21 | Decision points (#36, ADR-0002): the agent is asked only when a card play is legal and no noop hold runs; noop holds 3 ticks (configurable); skipped-tick rewards are summed into the step; the Session RL opponent follows the same schedule. Observation and action layout unchanged. |
| 2026-10-21 | Target locking (#48): troops and towers keep their target until it dies or leaves range instead of re-picking the closest every tick. Observation and action layout unchanged. |
| 2026-10-21 | Pocket deploy zone (#50, ADR-0006): a fallen enemy princess tower opens a 4 × 9 pocket for its destroyer, humans only; the snapshot carries `pockets`. Action mask, zones and observation are unchanged. |
| 2026-10-23 | Zone layout v2 and the P1 lane fix (#38, ADR-0002): zones 0–10 keep their indices on the new coordinates (back zones behind the king, troops only; mid at the princess towers; centred pull zones). The player 1 observation mirrors only y (x unchanged), fixing the lane mismatch. 45 actions and 169 dims unchanged, but a model trained on the old zones or the 180° view is not valid. |
| 2026-10-23 | Outcome reward with potential shaping (#41, ADR-0002): win/loss/draw plus Crown and tower-HP shaping per decision step, all weights configurable; the tower-HP-only per-tick reward is removed and `StepResult` no longer carries a reward. Observation and action layout unchanged. |
| 2026-10-23 | Push Spell zones (#39, ADR-0002): zones 11 and 12 (spell-push-L / -R) aim a spell at the best enemy cluster in a lane and are legal only while that lane holds an enemy unit or building. `NUM_ZONES` 11 → 13, `NUM_ACTIONS` 45 → 53, `divmod(action − 1, 13)`; the observation is unchanged. A model trained on the 45-action layout is not valid. |
| 2026-10-23 | Observation v2 (#40, ADR-0002): `OBS_DIM` 169 → 278. The 24 distance-sorted unit slots are replaced by a permutation-invariant grid (2 owners × 2 lanes × 8 depth bins × 6 unit cards, summed HP / max HP capped at 1); an elixir-advantage feature and the opponent's last 4 plays (from the Board's per-player play history) are added. Actions are unchanged. v1 and 169-dim checkpoints are ignored at load. |
| 2026-10-23 | Training opponents, curriculum and seeds (#42, ADR-0002): `"logic-eps"` (ε-`LogicAgent`, ε = 0.2) and frozen-policy opponents; `cr-rl-train` runs 12 `SubprocVecEnv` envs with env-side masks, phase 1 vs `RandomAgent` then phase 2 with 8 / 2 / 2 `LogicAgent` / ε-`LogicAgent` / `RandomAgent` (`--no-curriculum` starts in phase 2); every episode gets a seed derived from the run seed, env index and episode counter, which removes the fixed-seed limitation. The separate `cr-rl-curriculum` experiment is removed. Observation and action layout unchanged. |
| 2026-10-23 | Overtime progress (#59, ADR-0002): one feature appended as the last observation element, `clip((time − 180) / 120, 0, 1)`, so the agent can tell how much Overtime is left; `OBS_DIM` 278 → 279, match time keeps its meaning. 278-dim checkpoints are ignored at load. |
| 2026-10-23 | Checkpoint selection (#62, ADR-0002): a run picks its model by win rate vs `LogicAgent` on 100 fixed Selection seeds every 50k steps and on the final model, ties to the later checkpoint; every evaluated checkpoint and its win rate are kept (`models/checkpoints/`, `models/selection.json`). The shaped-reward `MaskableEvalCallback` and the 100k `CheckpointCallback` are removed. Observation and action layout unchanged. |
| 2026-10-23 | Self-play Training phase (#64, ADR-0002): a run has three Training phases (warm-up, scripted mix, self-play mix) selected by `--layout full / no-curriculum / no-self-play`, which replaces `--no-curriculum` and `--phase1-fraction`. The self-play mix trains against a pool of 3 Past selves seeded from the last 3 selection checkpoints; every 100k steps the current model joins by winning at least 45% of 50 matches against the pool. Decisions are logged to `models/pool.json`. Observation and action layout unchanged. |
| 2026-10-23 | Report-seed evaluation and the Ship gate (#63, ADR-0002): `cr-rl-report` plays each run's selected checkpoint on 200 Report seeds (`2_000_000 + i`) vs `LogicAgent` and `RandomAgent` with Wilson intervals, mean return, length and reproducibility metadata, ships the run with the best Selection win rate and states the Ship gate verdict on its Report results. Observation and action layout unchanged. |
| 2026-10-23 | Head-to-head (#65, ADR-0002): `evaluate_head_to_head()` plays two models on every Report seed from both sides (400 matches) and reports A's wins, losses and draws with a 95% Wilson interval, the per-side split and the Report-seed metadata. Observation and action layout unchanged. |
| 2026-10-23 | Documentation fix (#57): minibatches per epoch 8 → 12 (3072-transition rollout) and 1M steps ≈ 5,000–38,000 matches instead of 555, both checked against the code. ADR-0002 records the training-review decisions; they are not implemented yet. |
| 2026-10-23 | Run plans (#66, ADR-0002): `cr-rl-final` (3 seeds x 1M steps, shipped run, Ship gate and budget rule) and `cr-rl-ablations` (full, no-shaping, no-curriculum, no-self-play x 3 seeds x 500k steps, per-arm aggregation, full vs no-self-play head-to-head), each with curriculum metrics per run; `train()` takes `reward_weights`. Observation and action layout unchanged. |
| 2026-10-26 | v2 results (#44): final configuration and ablations trained and evaluated (see [Results](#v2-model)); the shipped run passes the Ship gate and is the web RL Opponent. `cr-rl-final` copies a passing shipped run to `models/ppo_cr_best.zip` and plays each run's selected checkpoint against its final model; `cr-rl-ablations` adds the 3 × 3 full vs no-self-play head-to-head. Coach thresholds retuned to the outcome scale and the policy-probability cutoffs removed; `cr-rl-coach-validate` reports the quantiles they come from. Observation and action layout unchanged. |
| 2026-10-26 | Run-plan summary (#70): `cr-rl-results` prints the plans' results from `results.json`, `manifest.json` and `selection.json` without loading a model: per-run selected step and Training phase, Report win rates, per-arm mean ± sd and curriculum metrics, head-to-head grid with row and column means, selection curves, and a warning when a run selected a checkpoint from before self-play; `--json` prints the same summary. Each thesis run's `manifest.json` and `selection.json` are now committed. Observation and action layout unchanged. |
| 2026-10-26 | v3 plan driver (#79, ADR-0007): `cr-rl-v3` runs two generations of Exploiter + self-play fine-tuning per seed from the v2 Final models, selects generation-2 checkpoints by the reference pool, evaluates on the Report seeds, ships only if the target is met and runs the Arrows experiment. The Model catalogue gains `v2-shipped` (`models/ppo_cr_v2_shipped.zip`); its default entry is now `shipped`. `cr-rl-results` shows the target verdict and Exploiter records. Observation and action layout unchanged. |
| 2026-10-26 | Model picker (#69): the Model catalogue (`v2-shipped`, `v2-self-play`) lets the player choose the RL Opponent's model; `GET /api/models` lists the catalogue without file paths, `POST /api/sessions` takes a catalogue `model` id, each model is loaded once at startup, and `/api/health` reports `shipped_model_available` instead of a file path. The Coach and `cr-rl-final` keep the Shipped model. `models/ppo_cr_self_play.zip` is the full-seed0 1M final model, evaluated on the Report seeds. Observation and action layout unchanged. |
| 2026-10-29 | v3 results (#80, ADR-0007 Outcome): the v3 run missed the target (73.5% vs `LogicAgent`, 78.0% head-to-head vs the v2 Shipped model), so the v2 Shipped model stays the Shipped model and the Coach's model; the v3 Selected model joins the Model catalogue as `v3` (`models/ppo_cr_v3.zip`). The v3 results, Reference pool scores, Exploiter records and both Arrows results are committed; `cr-rl-results` skips a `results.json` that is not a run plan's (the Arrows experiment's). Observation and action layout unchanged. |
| 2026-11-24 | Coach validation redesigned (see [Coach validation](#coach-validation)): `cr-rl-coach-validate` grades a Noisy proxy, `LogicAgent` with random plays (ε ∈ {0, 0.25, 0.5, 0.75, 1}) against `LogicAgent`, `RandomAgent`, v2 and v3 with both Coach models, calibrates each model's thresholds on the Selection seeds (ΔV quantiles 0.10 / 0.25) and measures on the Report seeds; it writes `experiment_runs/coach_validation/results.json` (committed) and `moves.jsonl` (local) instead of `models/stats/coach_validation.json`, which stays as the historical v2 measurement. `GradeThresholds` and `classify_grade()` added; the product Coach keeps the v2 Shipped model and the fixed thresholds −0.20 / −0.10. Observation and action layout unchanged. |
| 2026-11-29 | [Evaluation bar](#evaluation-bar) (ADR-0008): the bar shows the win chance σ(1.676 · A) of the v3 Critic advantage A = V(player) − V(opponent) instead of the Coach model's V(s) min-max stretched over the match; the Hint carries `advantage` and `win_prob`, the panel shows A as a signed number, and `/api/health` reports `eval_bar_available`. Hints, grades and Key moments are unchanged. Observation and action layout unchanged. |
| 2026-11-29 | Key moments and the Match review follow the [Evaluation bar](#evaluation-bar) (#90): the server samples the bar's win chance every 0.5 s in every mode; a Key moment is a swing of at least `KEY_MOMENT_SWING` = 0.115 ([measured](#key-moment-threshold) from the Eval bar check traces), noted in points of win chance; `key_moment` carries `swing` instead of `delta_value`, the review's Key moments carry `swing` and `win_prob`, and its `evaluation` samples carry `win_prob` instead of `value`, plotted 0–100%. `KEY_MOMENT_DELTA_V` and the Coach's `KeyMomentTracker` are removed (the tracker moved to `cr_rl/coach/eval_bar.py`). Grades and ΔV unchanged. Observation and action layout unchanged. |
| 2026-11-29 | [Eval bar check](#eval-bar-check): `cr-rl-eval-bar` plays the Coach validation's design (Selection and Report seeds) reading both Critics every 0.5 s and compares the old bar, raw V0, the Critic advantage A and tower HP (pair accuracy over time, increment over tower HP and crowns, start, role-swap and lane-flip checks), fits the map σ(k·A) on the Selection seeds (k = 1.676 for v3, `EVAL_BAR_SLOPE`) and measures its calibration on the Report seeds; writes `experiment_runs/eval_bar/results.json` (committed) and the thesis figures (`--plots-only`). `cr_rl.stats.metrics` gains `StratifiedPairs`, `fit_logistic` and the reliability helpers. Observation and action layout unchanged. |
| 2026-11-30 | Coach Hints from v3 (ADR-0009): the Coach's Hints, top 3, `best` grade, feedback best move and Placement-advantage grades use the Model catalogue's `v3` entry in every mode, whatever RL Opponent is picked; without a usable v3 file the Shipped model, without both the heuristic. `ModelCatalogue.coach_model()`, `SessionManager.coach_model_id` / `GameSession.coach_model_id` name the entry in use and `/api/health` reports it as `coach_model`. [Hint check](#hint-check): `cr-rl-hint-check` plays a Hinted proxy (`LogicAgent` following the Hint with probability p) against the Coach validation's opponents on the Report seeds and writes `experiment_runs/hint_check/results.json` (committed); following every Hint wins 69.5% with v3 and 59.8% with v2, against 43.1% for `LogicAgent`. `eval_bar_check.match_workers` is the shared worker pool of both checks. Observation and action layout unchanged. |
| 2026-11-30 | Move grades from the Placement advantage (ADR-0010): `CoachEngine.grade_move` takes the `opponent` and grades a non-best move by V(move) − mean V over the card's legal zones, each after 3 s (`PLACEMENT_ROLLOUT_TICKS` = 30) with the player waiting and a copy of the opponent acting; per-model `PLACEMENT_THRESHOLDS` (`v3` −0.0616 / −0.0129, default; `shipped` −0.0703 / −0.0189) replace `BLUNDER_DELTA_V` / `INACCURACY_DELTA_V`; the server passes the session's player 1. Wire: `feedback` and the review's `move_log` carry `placement_advantage` and `better_zone` instead of `delta_value` (the move log also drops `value_before` / `value_after`); the review ranks strongest and weakest moves by Placement advantage; the Coach panel shows the last move's grade and its Better placement. `cr-rl-coach-validate` grades with the new signal (results schema 3: `known_groups_advantage`, `advantage_percentiles`, no `fixed` threshold set). Observation and action layout unchanged. |
