"""Game sessions — asyncio loop ticking the Board in real time.

One session = one human (P0) vs bot/RL (P1) match. The game engine is
shared with RL training (no risk of logic divergence); the session adds
unit identifiers, real-time cadence and the coaching layer.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from dataclasses import asdict
from typing import Any, Optional

from cr_rl.game.board import (
    ARENA_LENGTH,
    ARENA_WIDTH,
    BACK_EDGE_MARGIN,
    BRIDGE_HALF_WIDTH,
    BRIDGE_LANE_X,
    DEPLOY_ZONES,
    RIVER_HALF_WIDTH,
    RIVER_Y,
    TICK_DT,
    TOWER_LAYOUT,
    Board,
)
from cr_rl.game.cards import DECK, cards_dic
from cr_rl.game.decisions import ScheduledAgent
from cr_rl.coach.eval_bar import KeyMomentTracker, advantage, win_probability
from cr_rl.coach.evaluator import DEFAULT_THRESHOLDS, GRADE_SCORE, HINT_EVERY_TICKS, PLACEMENT_THRESHOLDS, CoachEngine
from cr_rl.coach.inference import PolicyInspector
from cr_rl.agents.logic import LogicAgent
from cr_rl.agents.rl import RLAgent
from cr_rl.server.model_catalogue import EVAL_BAR_MODEL_ID, ModelCatalogue
from cr_rl.server.review import pick_strongest_weakest
from cr_rl.server.protocol import (
    ErrorMsg,
    EventMsg,
    FeedbackMsg,
    HelloMsg,
    HintMsg,
    KeyMomentMsg,
    PocketState,
    ServerMessage,
    HitState,
    SnapshotMsg,
    SpellState,
    TowerState,
    TroopState,
)

logger = logging.getLogger(__name__)

MODE_COACH = "coach"  # vs LogicAgent + coach hints
MODE_VS_BOT = "vs_bot"  # vs LogicAgent
MODE_VS_RL = "vs_rl"  # vs trained PPO model
VALID_MODES = frozenset({MODE_COACH, MODE_VS_BOT, MODE_VS_RL})

MIN_SPEED = 0.25
MAX_SPEED = 4.0


def arena_config() -> dict:
    """Static arena configuration for the client (hello message)."""
    return {
        "arena_width": ARENA_WIDTH,
        "arena_length": ARENA_LENGTH,
        "river_y": RIVER_Y,
        "river_half_width": RIVER_HALF_WIDTH,
        "bridge_lane_x": list(BRIDGE_LANE_X),
        "bridge_half_width": BRIDGE_HALF_WIDTH,
        "back_edge_margin": BACK_EDGE_MARGIN,
        "deploy_zones": {
            str(p): [
                {"name": z.name, "x": z.x, "y": z.y, "card_types": sorted(z.card_types)}
                for z in zones
            ]
            for p, zones in DEPLOY_ZONES.items()
        },
        "tower_layout": {
            str(p): {k: list(v) for k, v in layout.items()} for p, layout in TOWER_LAYOUT.items()
        },
        "cards": {name: stats for name, stats in cards_dic.items()},
        "deck": list(DECK),
        "tick_dt": TICK_DT,
    }


class GameSession:
    """One match: Board state + opponent + coach; tick() is thread-safe."""

    def __init__(
        self,
        session_id: str,
        mode: str,
        inspector: PolicyInspector,
        *,
        lang: str = "en",
        seed: Optional[int] = None,
        rl_model: Any = None,
        rl_model_id: Optional[str] = None,
        bar_inspector: Optional[PolicyInspector] = None,
        coach_model_id: Optional[str] = None,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Nieznany tryb gry: {mode!r}")
        self.id = session_id
        self.mode = mode
        self.lang = lang
        self._seed = seed

        self.board = Board(seed=seed)
        self.board.reset(seed=seed)
        # the Coach runs in every mode to build the Match review; only Coach mode shows it live.
        # `coach_model_id` is the catalogue id of the inspector's model (None: heuristic or not from the catalogue)
        thresholds = PLACEMENT_THRESHOLDS.get(coach_model_id, DEFAULT_THRESHOLDS)  # grades follow the Coach's model
        self.coach = CoachEngine(inspector, lang=lang, thresholds=thresholds)
        self.coach_model_id = coach_model_id
        self.coach_enabled = mode == MODE_COACH
        # the evaluation bar's critic (v3), separate from the Coach's model; it also drives the Key moments
        # and the Match review's evaluation in every mode (ADR-0008)
        self._bar_inspector = bar_inspector
        # the RL Opponent plays an already loaded model; without one it is the rule-based bot
        plays_rl = mode == MODE_VS_RL and rl_model is not None
        self.model_id = rl_model_id if plays_rl else None
        self.opponent = (
            # asked only at Decision points, as in training
            ScheduledAgent(RLAgent(model=rl_model, deterministic=True)) if plays_rl else LogicAgent()
        )

        self.paused = False
        self.speed = 1.0
        self.tick_count = 0

        self._lock = threading.Lock()
        self._running = False
        self._next_entity_id = 1
        self._key_moments = KeyMomentTracker(lang=lang)
        self.move_log: list[dict] = []
        self.evaluation: list[dict] = []  # {time, win_prob} of the evaluation bar, one per Hint interval
        self._alive_towers = self._tower_ids_alive()
        self._tower_id_map = self._build_tower_id_map()

    def _build_tower_id_map(self) -> dict[int, str]:
        """Tower object → stable id mapping (e.g. 'p0_king', 'p1_l')."""
        suffix = {"Tower_L": "l", "Tower_R": "r", "King_Tower": "king"}
        by_pos = {
            (player, pos[0], pos[1]): f"p{player}_{suffix[key]}"
            for player, layout in TOWER_LAYOUT.items()
            for key, pos in layout.items()
        }
        return {id(t): by_pos[(t.owner, t.x, t.y)] for t in self.board.towers}

    def _tower_ids_alive(self) -> set[str]:
        suffix = {"Tower_L": "l", "Tower_R": "r", "King_Tower": "king"}
        alive = set()
        for player, layout in TOWER_LAYOUT.items():
            for key, pos in layout.items():
                tower = next(
                    (t for t in self.board.towers if t.owner == player and t.x == pos[0] and t.y == pos[1]),
                    None,
                )
                if tower is not None and tower.alive:
                    alive.add(f"p{player}_{suffix[key]}")
        return alive

    # --- client interaction (thread-safe, called from executors) ---

    def handle_play(self, card: str, x: float, y: float) -> list[ServerMessage]:
        """Human play: graded by the coach BEFORE execution, then pending."""
        with self._lock:
            if self.board.done:
                return [ErrorMsg(message="Match finished")]
            if not self.board.card_in_hand(0, card):
                return [ErrorMsg(message=f"Card not in hand: {card}")]
            if not self.board.can_play_card_at(0, card, x, y):
                return [
                    ErrorMsg(
                        message="Cannot play this card: check elixir and the deploy area"
                    )
                ]

            messages: list[ServerMessage] = []
            # the look-ahead plays copies of the real opponent, so grading changes neither it nor the board
            grade = self.coach.grade_move(self.board, card, x, y, player=0, opponent=self.opponent)
            self.move_log.append({"time": self.board.time, **asdict(grade)})
            if self.coach_enabled:
                messages.append(
                    FeedbackMsg(
                        grade=grade.grade,
                        score=grade.score,
                        card=grade.card,
                        zone=grade.zone,
                        human_prob=grade.human_prob,
                        placement_advantage=grade.placement_advantage,
                        better_zone=grade.better_zone,
                        best_card=grade.best_card,
                        best_zone=grade.best_zone,
                        reason=grade.reason,
                    )
                )
            self.board.set_pending_play(0, (card, x, y))
            return messages

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self.paused = paused

    def set_speed(self, value: float) -> None:
        with self._lock:
            self.speed = max(MIN_SPEED, min(MAX_SPEED, value))

    def rematch(self, seed: Optional[int] = None) -> None:
        with self._lock:
            new_seed = seed if seed is not None else (self._seed or 0) + 1000
            self._seed = new_seed
            self.board.reset(seed=new_seed)
            self.tick_count = 0
            self.paused = False
            self.move_log.clear()
            self.evaluation.clear()
            self._key_moments.reset()
            self.opponent.reset()
            self._tower_id_map = self._build_tower_id_map()
            self._alive_towers = self._tower_ids_alive()

    # --- game loop ---

    def tick(self) -> list[ServerMessage]:
        """One simulation step + messages (snapshot, hint, events). Thread-safe."""
        with self._lock:
            self.tick_count += 1

            action_p1 = self.opponent.choose_action(self.board, player=1)
            result = self.board.step(0, action_p1=action_p1)

            messages: list[ServerMessage] = [self.build_snapshot()]

            if self.tick_count % HINT_EVERY_TICKS == 0:
                messages.extend(self._sample_evaluation())

            messages.extend(self._detect_tower_events())

            if result.terminated or result.truncated:
                messages.append(self._match_end_event())

            return messages

    def _sample_evaluation(self) -> list[ServerMessage]:
        """Records the bar's win chance and Key moments; returns the live Coach messages (Coach mode only)."""
        messages: list[ServerMessage] = []
        bar_advantage, bar_win_prob = self._eval_bar()
        if self.coach_enabled:
            suggestion = self.coach.suggest(self.board, player=0)
            messages.append(
                HintMsg(
                    card=suggestion.card,
                    slot=suggestion.slot,
                    zone=suggestion.zone,
                    prob=suggestion.prob,
                    value=suggestion.value,
                    reason=suggestion.reason,
                    hint=suggestion.hint,
                    top=suggestion.top,
                    source=suggestion.source,
                    aim=suggestion.aim,
                    advantage=bar_advantage,
                    win_prob=bar_win_prob,
                )
            )
        if bar_win_prob is not None:
            self.evaluation.append({"time": self.board.time, "win_prob": bar_win_prob})
        moment = self._key_moments.update(self.board.time, bar_win_prob)
        if moment is not None and self.coach_enabled:
            messages.append(KeyMomentMsg(time=moment.time, swing=moment.swing, note=moment.note))
        return messages

    def _eval_bar(self) -> tuple[Optional[float], Optional[float]]:
        """The player's Critic advantage and win chance for the evaluation bar; (None, None) without the critic."""
        if self._bar_inspector is None:
            return None, None
        value = advantage(self._bar_inspector, self.board, player=0)
        return (None, None) if value is None else (value, win_probability(value))

    async def run(self, outbox: asyncio.Queue) -> None:
        """Real-time loop; tick runs in an executor so it does not block the loop."""
        self._running = True
        loop = asyncio.get_running_loop()
        try:
            while self._running:
                await asyncio.sleep(TICK_DT / self.speed)
                with self._lock:
                    skip = self.paused or self.board.done
                if skip:
                    continue
                messages = await loop.run_in_executor(None, self.tick)
                for message in messages:
                    outbox.put_nowait(message.model_dump(exclude_none=True))
        except asyncio.CancelledError:
            raise
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False

    def hello(self) -> HelloMsg:
        return HelloMsg(
            session_id=self.id,
            mode=self.mode,
            coach_enabled=self.coach_enabled,
            lang=self.lang,
            config=arena_config(),
        )

    # --- messages ---

    def build_snapshot(self) -> SnapshotMsg:
        board = self.board
        troops = []
        for troop in board.troops:
            if not troop.alive:
                continue
            sid = getattr(troop, "_sid", None)
            if sid is None:
                sid = self._next_entity_id
                self._next_entity_id += 1
                troop._sid = sid
            troops.append(
                TroopState(
                    id=sid,
                    card=troop.name,
                    owner=troop.owner,
                    x=round(troop.x, 3),
                    y=round(troop.y, 3),
                    hp=round(troop.hp, 1),
                    max_hp=float(troop.max_hp),
                    deploy_remaining=troop.deploy_remaining,
                )
            )

        spells = []
        for effect in board.spell_effects:
            sid = getattr(effect, "_sid", None)
            if sid is None:
                sid = self._next_entity_id
                self._next_entity_id += 1
                effect._sid = sid
            spells.append(
                SpellState(
                    id=sid,
                    card=effect.card,
                    owner=effect.owner,
                    x=effect.x,
                    y=effect.y,
                    start_x=effect.start_x,
                    start_y=effect.start_y,
                    radius=effect.radius,
                    age=round(effect.age, 3),
                    travel_time=effect.travel_time,
                )
            )

        towers = [
            TowerState(
                id=self._tower_id_map[id(tower)],
                name=tower.name,
                owner=tower.owner,
                x=tower.x,
                y=tower.y,
                hp=round(tower.hp, 1),
                max_hp=float(tower.max_hp),
                alive=tower.alive,
            )
            for tower in board.towers
        ]

        hits = [
            HitState(
                owner=hit.owner,
                from_x=round(hit.from_x, 3),
                from_y=round(hit.from_y, 3),
                x=round(hit.x, 3),
                y=round(hit.y, 3),
                damage=hit.damage,
                ranged=hit.ranged,
            )
            for hit in board.hit_events
        ]
        return SnapshotMsg(
            tick=self.tick_count,
            time=round(board.time, 2),
            phase=board.phase,
            clock=round(board.clock, 2),
            elixir=[round(e, 2) for e in board.elixir],
            king_active=[board.is_king_active(p) for p in (0, 1)],
            towers=towers,
            troops=troops,
            spells=spells,
            hits=hits,
            pockets=[
                PocketState(x_min=x0, x_max=x1, y_min=y0, y_max=y1)
                for x0, x1, y0, y1 in board.pocket_zones(0)
            ],
            hand=board.get_hand(0),
            next_card=board.get_next_card(0),
            crowns=board.crowns,
            done=board.done,
            winner=board.winner,
        )

    def _detect_tower_events(self) -> list[EventMsg]:
        alive_now = self._tower_ids_alive()
        destroyed = self._alive_towers - alive_now
        self._alive_towers = alive_now
        return [
            EventMsg(kind="tower_down", detail={"tower": tower_id, "time": self.board.time})
            for tower_id in sorted(destroyed)
        ]

    def _match_end_event(self) -> EventMsg:
        scores = [m["score"] for m in self.move_log]
        grade_counts: dict[str, int] = {}
        for entry in self.move_log:
            grade_counts[entry["grade"]] = grade_counts.get(entry["grade"], 0) + 1
        top_moments = sorted(
            self._key_moments.moments, key=lambda m: abs(m.swing), reverse=True
        )[:5]
        strongest, weakest = pick_strongest_weakest(self.move_log)
        return EventMsg(
            kind="match_end",
            detail={
                "winner": self.board.winner,
                "crowns": self.board.crowns,
                "time": self.board.time,
                "moves": len(self.move_log),
                "mean_score": (sum(scores) / len(scores)) if scores else None,
                "grade_counts": grade_counts,
                "key_moments": [asdict(m) for m in top_moments],
                "evaluation": self.evaluation,
                "move_log": self.move_log,
                "strongest": strongest,
                "weakest": weakest,
            },
        )


class SessionManager:
    """Registry of active sessions; shared PolicyInspectors and Model catalogue (each model once in RAM).

    `inspector` holds the Shipped model; the Coach and the evaluation bar read catalogue entries.
    """

    def __init__(
        self, inspector: Optional[PolicyInspector] = None, catalogue: Optional[ModelCatalogue] = None
    ):
        self.inspector = inspector or PolicyInspector()
        self.catalogue = catalogue or ModelCatalogue(self.inspector.model)
        # the evaluation bar always reads the v3 critic, whatever model the Coach uses (ADR-0008);
        # it reuses the catalogue's loaded copy and has no model when the v3 file is missing
        self.bar_inspector = PolicyInspector(None, model=self.catalogue.model(EVAL_BAR_MODEL_ID))
        # the Coach's Hints and grades use the v3 entry whatever the RL Opponent plays, else the Shipped
        # model, else the heuristic Coach (ADR-0009)
        self.coach_model_id, coach_model = self.catalogue.coach_model()
        self.coach_inspector = PolicyInspector(None, model=coach_model)
        self._sessions: dict[str, GameSession] = {}

    def create(
        self, mode: str, lang: str = "en", seed: Optional[int] = None, model_id: Optional[str] = None
    ) -> GameSession:
        """New session; raises ModelNotAvailable for a `model_id` that is unknown or unavailable."""
        playing = self.catalogue.resolve(model_id)
        rl_model_id, rl_model = playing if playing else (None, None)
        session = GameSession(
            str(uuid.uuid4()), mode, self.coach_inspector, lang=lang, seed=seed,
            rl_model=rl_model, rl_model_id=rl_model_id, bar_inspector=self.bar_inspector,
            coach_model_id=self.coach_model_id,
        )
        self._sessions[session.id] = session
        logger.info("Created session %s (mode=%s)", session.id, mode)
        return session

    def get(self, session_id: str) -> Optional[GameSession]:
        return self._sessions.get(session_id)

    def discard(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.stop()
            logger.info("Closed session %s", session_id)

    def __len__(self) -> int:
        return len(self._sessions)
