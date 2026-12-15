"""SQLAlchemy 2 ORM models.

Every table that receives tracker output carries a ``run_id``: one value per
*tracker incarnation* (manager boot + epoch). Tracker identifiers (shoe ids,
card uids) restart after a process restart or a counting-settings change, so
``run_id`` keeps the rows of different incarnations apart.
"""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy import JSON, Boolean, Float, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

__all__ = [
    "Base",
    "TableRecord",
    "ShoeRow",
    "CardEventRow",
    "HistoryPointRow",
    "AlertRow",
    "PaperBetRow",
    "SimRunRow",
    "SettingRow",
]


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[Any]: JSON}


class TableRecord(Base):
    __tablename__ = "tables"

    table_id: Mapped[str] = mapped_column(String(200), primary_key=True)
    physical_key: Mapped[str] = mapped_column(String(300), index=True)
    provider: Mapped[str] = mapped_column(String(64))
    provider_table_id: Mapped[str] = mapped_column(String(200))
    table_name: Mapped[str] = mapped_column(String(300))
    casino: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    descriptor: Mapped[dict[str, Any]] = mapped_column(JSON)
    sources: Mapped[list[Any]] = mapped_column(JSON, default=list)
    first_seen: Mapped[float] = mapped_column(Float)
    last_seen: Mapped[float] = mapped_column(Float)
    last_snapshot: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    last_snapshot_ts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class ShoeRow(Base):
    __tablename__ = "shoes"
    __table_args__ = (UniqueConstraint("run_id", "shoe_id", name="uq_shoe_run"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64))
    table_id: Mapped[str] = mapped_column(String(200), index=True)
    shoe_id: Mapped[str] = mapped_column(String(260))
    number: Mapped[int] = mapped_column(Integer)
    started_ts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ended_ts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confirmed_start: Mapped[bool] = mapped_column(Boolean)
    start_evidence: Mapped[list[Any]] = mapped_column(JSON, default=list)
    rounds: Mapped[int] = mapped_column(Integer, default=0)
    cards_removed: Mapped[int] = mapped_column(Integer, default=0)
    cards_counted: Mapped[int] = mapped_column(Integer, default=0)
    penetration_pct: Mapped[float] = mapped_column(Float, default=0.0)
    max_true_count: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    min_true_count: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    final_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)


class CardEventRow(Base):
    __tablename__ = "card_events"
    __table_args__ = (UniqueConstraint("run_id", "uid", name="uq_card_run"), Index("ix_card_table_ts", "table_id", "ts"))

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64))
    uid: Mapped[str] = mapped_column(String(400))
    table_id: Mapped[str] = mapped_column(String(200))
    shoe_id: Mapped[str] = mapped_column(String(260))
    round_id: Mapped[str] = mapped_column(String(200))
    seat: Mapped[str] = mapped_column(String(32))
    hand: Mapped[int] = mapped_column(Integer)
    position: Mapped[int] = mapped_column(Integer)
    state: Mapped[str] = mapped_column(String(16))
    rank: Mapped[Optional[str]] = mapped_column(String(2), nullable=True)
    confidence: Mapped[float] = mapped_column(Float)
    role: Mapped[str] = mapped_column(String(32))
    ts: Mapped[float] = mapped_column(Float)
    flagged: Mapped[bool] = mapped_column(Boolean, default=False)
    tag: Mapped[float] = mapped_column(Float, default=0.0)


class HistoryPointRow(Base):
    __tablename__ = "history_points"
    __table_args__ = (Index("ix_hist_table_ts", "table_id", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64))
    table_id: Mapped[str] = mapped_column(String(200))
    shoe_id: Mapped[str] = mapped_column(String(260))
    round_id: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    kind: Mapped[str] = mapped_column(String(32))
    ts: Mapped[float] = mapped_column(Float)
    running_count: Mapped[float] = mapped_column(Float)
    true_count: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    true_count_raw: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    decks_remaining: Mapped[float] = mapped_column(Float)
    penetration_pct: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    #: modelled advantage at this point (None when the count was not valid)
    advantage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class AlertRow(Base):
    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ts: Mapped[float] = mapped_column(Float, index=True)
    kind: Mapped[str] = mapped_column(String(32))
    table_id: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    table_name: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    severity: Mapped[str] = mapped_column(String(16))
    message: Mapped[str] = mapped_column(Text)
    url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    channels: Mapped[list[Any]] = mapped_column(JSON, default=list)


class PaperBetRow(Base):
    __tablename__ = "paper_bets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ts: Mapped[float] = mapped_column(Float, index=True)
    table_id: Mapped[str] = mapped_column(String(200), index=True)
    table_name: Mapped[str] = mapped_column(String(300))
    round_id: Mapped[str] = mapped_column(String(200))
    amount: Mapped[float] = mapped_column(Float)
    units: Mapped[float] = mapped_column(Float)
    true_count: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    advantage: Mapped[float] = mapped_column(Float)
    expected_value: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16))
    outcome_net: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    settled_ts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    outcome_basis: Mapped[str] = mapped_column(String(64))
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    detail: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class SimRunRow(Base):
    __tablename__ = "sim_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    config: Mapped[dict[str, Any]] = mapped_column(JSON)
    result: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_ts: Mapped[float] = mapped_column(Float)
    finished_ts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class SettingRow(Base):
    __tablename__ = "settings_kv"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[Any] = mapped_column(JSON)
    updated_ts: Mapped[float] = mapped_column(Float)
