"""Simulated provider: real blackjack games dealt by :class:`~bjradar.providers.game.BlackjackGame`.

Everything produced here is labelled ``is_simulated=True`` / ``source=simulated``.

The default catalogue exercises every state the dashboard can show:

* different deck counts, S17/H17, 3:2 and 6:5, DAS, late surrender, RSA,
  split-to-4, peek / ENHC / ENHC-OBO, limits and seat occupancy;
* a continuous-shuffling-machine table (``shuffle_method=csm`` -> unsupported);
* a table that reshuffles after every round while its rules say
  ``shuffle_method=unknown`` - the core tracker has to *detect* it;
* most tables are joined mid-shoe (count ``incomplete`` until the next confirmed
  shuffle), two start at a fresh shoe;
* a "noisy" table that occasionally misses or flags cards (count ``invalid``
  until the next shoe), one table whose rules are not confirmed;
* occasional simulated disconnects (``sim_disconnect_prob`` per round): the feed
  drops, the game keeps dealing during the outage (sequence gap), the manager
  reconnects with back-off and the count stays invalid until the next shoe;
* the same physical table offered by two simulated casinos with equivalent
  physical keys (merged by key canonicalisation), and a second pair with
  *different* keys but the same game (merged by the card-sequence fingerprint).

Pacing: delays are the modelled real-time pauses divided by ``speed``;
``speed >= MAX_SPEED`` (or ``inf``) runs without sleeping (benchmarks).
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from bjradar.core.events import EventSource, RoundEnded
from bjradar.core.rules import DoubleRule, HoleCardRule, ShuffleMethod, SurrenderRule, TableRules

from .base import ProviderAdapter, ProviderConnectionError, StreamItem, TableDescriptor
from .game import BlackjackGame, GameProfile

log = logging.getLogger(__name__)

__all__ = ["SimulatedAdapter", "SimTableSpec", "default_catalog", "MAX_SPEED"]

#: speeds at or above this value run without any sleeping
MAX_SPEED = 1000.0


@dataclass
class SimTableSpec:
    """One simulated *physical* table and how it is offered."""

    game_id: str
    name: str
    profile: GameProfile
    min_bet: float
    max_bet: float
    currency: str = "EUR"
    variant: str = "Classic"
    start_mid_shoe: bool = True
    #: ``(table_id, casino, physical_key)`` per offering (several = same physical table)
    offerings: tuple[tuple[str, str, str], ...] = ()


def _r(**kw) -> TableRules:
    base = dict(shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    base.update(kw)
    return TableRules(**base)


def _base_specs() -> list[SimTableSpec]:
    """The varied single-offering tables (cycled when more tables are requested)."""
    return [
        SimTableSpec("sim-1", "SIM Blackjack Classic", GameProfile(_r(decks=8, penetration=0.75), mean_players=4, penetration=0.75), 5, 2500),
        SimTableSpec(
            "sim-2",
            "SIM Blackjack H17 Surrender",
            GameProfile(_r(decks=6, dealer_hits_soft17=True, surrender=SurrenderRule.LATE, penetration=0.80), mean_players=3, penetration=0.80),
            10,
            5000,
        ),
        SimTableSpec(
            "sim-3",
            "SIM Blackjack 6:5 Party",
            GameProfile(_r(decks=6, blackjack_payout=1.2, penetration=0.75), mean_players=6, penetration=0.75),
            2,
            500,
            variant="6:5",
        ),
        SimTableSpec(
            "sim-4",
            "SIM European No-Hole-Card",
            GameProfile(_r(decks=6, hole_card=HoleCardRule.ENHC, penetration=0.70), mean_players=4, penetration=0.70, noise="noisy"),
            5,
            1000,
            variant="European (ENHC)",
        ),
        SimTableSpec(
            "sim-5",
            "SIM Speed Blackjack CSM",
            GameProfile(_r(decks=8, shuffle_method=ShuffleMethod.CSM), mean_players=5, reshuffle="csm", burn_cards=0),
            5,
            2000,
            variant="CSM",
        ),
        SimTableSpec(
            "sim-6",
            "SIM Blackjack Lounge (shuffle unknown)",
            GameProfile(_r(decks=8, shuffle_method=ShuffleMethod.UNKNOWN), mean_players=3, reshuffle="every_round"),
            10,
            2500,
        ),
        SimTableSpec(
            "sim-7",
            "SIM VIP Deep Penetration",
            GameProfile(
                _r(decks=6, surrender=SurrenderRule.LATE, max_split_hands=4, resplit_aces=True, penetration=0.85),
                mean_players=2,
                penetration=0.85,
            ),
            50,
            10000,
            variant="VIP",
            start_mid_shoe=False,
        ),
        SimTableSpec(
            "sim-8",
            "SIM Blackjack Vision-Feed (noisy)",
            GameProfile(_r(decks=8, penetration=0.70), mean_players=5, penetration=0.70, noise="noisy"),
            5,
            2500,
        ),
        SimTableSpec(
            "sim-9",
            "SIM Euro OBO (rules unconfirmed)",
            GameProfile(
                _r(decks=8, hole_card=HoleCardRule.ENHC_OBO, rules_confirmed=False, double_on=DoubleRule.NINE_TO_ELEVEN),
                mean_players=4,
                penetration=0.60,
            ),
            1,
            1000,
            variant="European (OBO)",
        ),
        SimTableSpec(
            "sim-10",
            "SIM 4-Deck H17",
            GameProfile(_r(decks=4, dealer_hits_soft17=True, penetration=0.78), mean_players=3, penetration=0.78),
            25,
            5000,
            start_mid_shoe=False,
        ),
    ]


def _dedupe_specs() -> list[SimTableSpec]:
    """Physical tables offered twice (dedupe demonstrations)."""
    return [
        SimTableSpec(
            "sim-riga7",
            "SIM Studio Riga Blackjack 7",
            GameProfile(_r(decks=8, penetration=0.80), mean_players=5, penetration=0.80),
            10,
            3000,
            offerings=(
                ("sim-alpha-bj7", "Simulated Casino Alpha", "Simulated Studio Riga / Blackjack 7"),
                ("sim-beta-bj7", "Simulated Casino Beta", "simulated studio riga - blackjack 7 "),
            ),
        ),
        SimTableSpec(
            "sim-mirror",
            "SIM Mirror Studio Blackjack",
            GameProfile(_r(decks=6, penetration=0.75), mean_players=4, penetration=0.75),
            5,
            2000,
            offerings=(
                ("sim-gamma-mirror", "Simulated Casino Gamma", "simulated:gamma-feed:table-12"),
                ("sim-delta-mirror", "Simulated Casino Delta", "simulated:delta-lobby:bj-a"),
            ),
        ),
    ]


def default_catalog(n_tables: int, *, include_dedupe_demo: bool = True) -> list[SimTableSpec]:
    """``n_tables`` physical tables: the varied base set (cycled with new ids) + dedupe pairs."""
    specs: list[SimTableSpec] = []
    extra = _dedupe_specs() if include_dedupe_demo else []
    n_base = max(0, n_tables - len(extra)) if n_tables >= 12 else n_tables
    if n_tables < 12:
        extra = []
    base = _base_specs()
    for i in range(n_base):
        tpl = base[i % len(base)]
        if i < len(base):
            specs.append(tpl)
        else:
            gid = f"sim-{i + 1}"
            specs.append(
                SimTableSpec(
                    gid,
                    f"{tpl.name} #{i // len(base) + 1}",
                    GameProfile(**{**tpl.profile.__dict__}),
                    tpl.min_bet,
                    tpl.max_bet,
                    tpl.currency,
                    tpl.variant,
                    tpl.start_mid_shoe,
                )
            )
    specs.extend(extra)
    return specs


_DISCONNECT = object()


class _GameRunner:
    """Runs one game and fans its events out to the subscribed table streams."""

    def __init__(self, spec: SimTableSpec, game: BlackjackGame, speed: float, p_disconnect: float, seed: Optional[int]) -> None:
        self.spec = spec
        self.game = game
        self.speed = speed
        self.max_speed = speed >= MAX_SPEED or math.isinf(speed)
        self.p_disconnect = p_disconnect
        self.rng = random.Random(None if seed is None else seed + 7919)
        self.subs: dict[str, asyncio.Queue] = {}
        self.has_subs = asyncio.Event()
        self.seq = 0
        self.outage_until = 0.0
        self.task: Optional[asyncio.Task] = None
        self.error: Optional[str] = None
        self.events_emitted = 0

    def subscribe(self, table_id: str, q: asyncio.Queue) -> None:
        self.subs[table_id] = q
        self.has_subs.set()
        if self.task is None or self.task.done():
            self.task = asyncio.get_running_loop().create_task(self._run(), name=f"sim-game-{self.spec.game_id}")

    def unsubscribe(self, table_id: str) -> None:
        q = self.subs.pop(table_id, None)
        if q is not None:
            # the runner may be blocked on ``put`` into this (full) queue: drain it so that
            # put completes and the game keeps running for the remaining subscribers
            while True:
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
        if not self.subs:
            self.has_subs.clear()

    async def _deliver(self, tid: str, q: asyncio.Queue, item) -> None:
        """Put ``item`` into a subscriber queue unless that subscriber has left."""
        if self.subs.get(tid) is not q:
            return  # unsubscribed since the snapshot was taken: never block on an orphan queue
        await q.put(item)

    async def _run(self) -> None:
        n = 0
        try:
            for delay, ev in self.game.events():
                if not self.subs:
                    await self.has_subs.wait()
                if self.max_speed:
                    n += 1
                    if n % 4 == 0:
                        await asyncio.sleep(0)
                elif delay > 0:
                    await asyncio.sleep(delay / self.speed)
                if ev is None:
                    continue
                self.seq += 1
                ev.seq = self.seq
                ev.ts = time.time()
                self.events_emitted += 1
                for tid, q in list(self.subs.items()):
                    await self._deliver(tid, q, ev.model_copy(update={"table_id": tid}))
                if isinstance(ev, RoundEnded) and self.p_disconnect > 0 and self.rng.random() < self.p_disconnect:
                    await self._outage()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive: surfaces as a provider error
            log.exception("simulated game %s crashed", self.spec.game_id)
            self.error = f"{type(exc).__name__}: {exc}"
            for q in list(self.subs.values()):
                try:
                    q.put_nowait(_DISCONNECT)
                except asyncio.QueueFull:
                    q.get_nowait()  # make room: the disconnect must reach the subscriber
                    q.put_nowait(_DISCONNECT)

    async def _outage(self) -> None:
        """Drop every subscriber; the game keeps dealing 1-2 rounds while nobody is connected."""
        duration = 0.0 if self.max_speed else self.rng.uniform(2.0, 8.0) / self.speed
        self.outage_until = time.time() + duration
        for tid, q in list(self.subs.items()):
            await self._deliver(tid, q, _DISCONNECT)
        for _ in range(self.rng.randint(1, 2)):
            self.seq += self.game.skip_round()


class SimulatedAdapter(ProviderAdapter):
    """Simulated live-blackjack provider (enabled by default; always labelled simulated)."""

    key = "simulated"
    name = "Simulator"
    description = (
        "Simulated live blackjack tables: real shuffled shoes, cut card, burn and hole cards, ENHC, splits and "
        "doubles played by virtual basic-strategy players. Synthetic data only - labelled SIMULATED everywhere."
    )
    simulated = True

    def __init__(
        self,
        n_tables: int = 12,
        *,
        speed: float = 1.0,
        seed: Optional[int] = 1234,
        p_disconnect: float = 0.004,
        p_miss: float = 0.004,
        include_dedupe_demo: bool = True,
        specs: Optional[list[SimTableSpec]] = None,
    ) -> None:
        super().__init__()
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.speed = speed
        self.seed = seed
        self.p_disconnect = p_disconnect
        self.specs = specs if specs is not None else default_catalog(n_tables, include_dedupe_demo=include_dedupe_demo)
        for s in self.specs:
            s.profile.p_miss = p_miss
        self._runners: dict[str, _GameRunner] = {}
        self._by_table: dict[str, SimTableSpec] = {}
        self._descriptors: list[TableDescriptor] = []
        for i, spec in enumerate(self.specs):
            offerings = spec.offerings or ((spec.game_id, "Simulator", f"simulated:{spec.game_id}"),)
            for table_id, casino, pkey in offerings:
                self._by_table[table_id] = spec
                rules = spec.profile.rules
                self._descriptors.append(
                    TableDescriptor(
                        table_id=table_id,
                        provider=self.key,
                        provider_table_id=table_id,
                        physical_key=pkey,
                        table_name=spec.name,
                        casino=casino,
                        url=None,
                        min_bet=spec.min_bet,
                        max_bet=spec.max_bet,
                        currency=spec.currency,
                        players=None,
                        seats_total=spec.profile.seats_total,
                        seats_available=None,
                        variant=spec.variant,
                        rules=rules,
                        phase="unknown",
                        is_simulated=True,
                        source=EventSource.SIMULATED,
                        notes=["Simulated table: synthetic data generated by Blackjack Radar's dealing engine."],
                    )
                )

    async def discover(self) -> list[TableDescriptor]:
        return [d.model_copy(deep=True) for d in self._descriptors]

    def _runner(self, table_id: str) -> _GameRunner:
        spec = self._by_table.get(table_id)
        if spec is None:
            raise ProviderConnectionError(f"unknown simulated table {table_id!r}")
        r = self._runners.get(spec.game_id)
        if r is None:
            idx = self.specs.index(spec)
            seed = None if self.seed is None else self.seed * 1000 + idx
            game = BlackjackGame(spec.game_id, spec.profile, seed=seed, start_mid_shoe=spec.start_mid_shoe)
            r = _GameRunner(spec, game, self.speed, self.p_disconnect, seed)
            self._runners[spec.game_id] = r
        return r

    async def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        runner = self._runner(table.table_id)
        if time.time() < runner.outage_until:
            raise ProviderConnectionError("simulated outage: table feed unavailable")
        if runner.error:
            raise ProviderConnectionError(f"simulated game failed: {runner.error}")
        q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        runner.subscribe(table.table_id, q)
        try:
            while True:
                item = await q.get()
                if item is _DISCONNECT:
                    raise ProviderConnectionError("simulated connection drop")
                yield item
        finally:
            runner.unsubscribe(table.table_id)

    def game_for(self, table_id: str) -> BlackjackGame:
        """The underlying game (tests / diagnostics)."""
        return self._runner(table_id).game

    async def close(self) -> None:
        for r in self._runners.values():
            if r.task is not None and not r.task.done():
                r.task.cancel()
        for r in self._runners.values():
            if r.task is not None:
                try:
                    await r.task
                except (asyncio.CancelledError, Exception):
                    pass
        self._runners.clear()
