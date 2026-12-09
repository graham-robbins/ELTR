"""
Type aliases, enums and data containers shared by the pipeline modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Protocol, TypeAlias

import pandas as pd

ContractID: TypeAlias = str
Category: TypeAlias = str
Price: TypeAlias = float
Volume: TypeAlias = int
Timestamp: TypeAlias = pd.Timestamp


class MarketStatus(Enum):
    """Kalshi market status."""

    OPEN = auto()
    CLOSED = auto()
    SETTLED = auto()
    FINALIZED = auto()
    UNKNOWN = auto()

    @classmethod
    def from_string(cls, status: str) -> MarketStatus:
        """Map a status string to a member, case-insensitively; others map to UNKNOWN."""
        mapping = {
            "open": cls.OPEN,
            "closed": cls.CLOSED,
            "settled": cls.SETTLED,
            "finalized": cls.FINALIZED,
        }
        return mapping.get(status.lower(), cls.UNKNOWN)


class EventRegime(Enum):
    """Event-relative period of an observation; distinct from the six microstructure states."""

    PRE_EVENT = auto()
    PREGAME = auto()
    IN_GAME = auto()
    HALFTIME = auto()
    POST_EVENT = auto()
    EVENT_RELEASE = auto()
    UNKNOWN = auto()


class DataFrequency(Enum):
    """Sampling frequency of a contract's timeseries."""

    SECOND = auto()
    MINUTE = auto()
    HOUR = auto()
    DAY = auto()


@dataclass
class OHLCV:
    """Open, high, low and close prices and volume for one interval."""

    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: int

    @property
    def is_valid(self) -> bool:
        """Whether the close price is present."""
        return self.close is not None

    @property
    def range(self) -> float | None:
        """High minus low, or None if either is missing."""
        if self.high is not None and self.low is not None:
            return self.high - self.low
        return None


@dataclass
class BidAsk:
    """Best bid and ask quote."""

    bid: float | None
    ask: float | None

    @property
    def spread(self) -> float | None:
        """Ask minus bid, or None if either is missing."""
        if self.bid is not None and self.ask is not None:
            return self.ask - self.bid
        return None

    @property
    def midpoint(self) -> float | None:
        """Midprice (bid + ask) / 2, or None if either is missing."""
        if self.bid is not None and self.ask is not None:
            return (self.bid + self.ask) / 2
        return None

    @property
    def spread_pct(self) -> float | None:
        """
        Spread divided by midpoint, the paper's s̃_t.

        None if a quote is missing or the midpoint is not positive.
        """
        mid = self.midpoint
        spread = self.spread
        if mid is not None and spread is not None and mid > 0:
            return spread / mid
        return None


@dataclass
class ContractMetadata:
    """One row of ``metadata.csv``; ``end_date`` is Kalshi's contractual expiration time."""

    contract_id: ContractID
    category: Category
    event_ticker: str
    title: str
    status: MarketStatus
    start_date: datetime | None
    end_date: datetime | None
    resolution_rule: str
    total_volume: int
    open_interest: int
    last_price: float | None

    @classmethod
    def from_series(cls, row: pd.Series) -> ContractMetadata:
        """Build from a ``metadata.csv`` row; ``category`` prefers ``pm_category``."""
        return cls(
            contract_id=row.get("contract_id", ""),
            category=row.get("pm_category", row.get("category", "Unknown")),
            event_ticker=row.get("event_ticker", ""),
            title=row.get("title", ""),
            status=MarketStatus.from_string(str(row.get("status", ""))),
            start_date=pd.to_datetime(row.get("start_date"), errors="coerce"),
            end_date=pd.to_datetime(row.get("end_date"), errors="coerce"),
            resolution_rule=row.get("resolution_rule", ""),
            total_volume=int(row.get("volume", 0) or 0),
            open_interest=int(row.get("open_interest", 0) or 0),
            last_price=float(row["last_price"]) if pd.notna(row.get("last_price")) else None,
        )


@dataclass
class ContractTimeseries:
    """
    Timeseries and metadata for one contract.

    ``data`` is indexed by UTC timestamp with one row per observation.
    """

    contract_id: ContractID
    category: Category
    data: pd.DataFrame
    metadata: ContractMetadata | None = None
    frequency: DataFrequency = DataFrequency.MINUTE
    event_time: Timestamp | None = None

    @property
    def n_observations(self) -> int:
        """Number of rows in ``data``."""
        return len(self.data)

    @property
    def date_range(self) -> tuple[Timestamp, Timestamp] | None:
        """First and last timestamps, or None if ``data`` is empty."""
        if self.data.empty:
            return None
        return self.data.index.min(), self.data.index.max()

    @property
    def duration_hours(self) -> float | None:
        """Hours from the first to the last timestamp, or None if ``data`` is empty."""
        if self.data.empty:
            return None
        start, end = self.date_range
        return (end - start).total_seconds() / 3600


@dataclass
class MarketDataset:
    """
    Contracts keyed by contract ID, with the metadata table.

    Iterating yields the `ContractTimeseries` objects.
    """

    contracts: dict[ContractID, ContractTimeseries] = field(default_factory=dict)
    metadata: pd.DataFrame | None = None

    def __len__(self) -> int:
        return len(self.contracts)

    def __iter__(self):
        return iter(self.contracts.values())

    def __getitem__(self, contract_id: ContractID) -> ContractTimeseries:
        return self.contracts[contract_id]

    def add(self, contract: ContractTimeseries) -> None:
        """Add a contract, replacing any with the same ID."""
        self.contracts[contract.contract_id] = contract

    def remove(self, contract_id: ContractID) -> None:
        """Remove a contract if present."""
        if contract_id in self.contracts:
            del self.contracts[contract_id]

    def filter_by_category(self, category: Category) -> MarketDataset:
        """Return a dataset of the contracts in ``category``; contracts are shared, not copied."""
        filtered = MarketDataset(metadata=self.metadata)
        for contract in self.contracts.values():
            if contract.category == category:
                filtered.add(contract)
        return filtered

    @property
    def categories(self) -> list[Category]:
        """Sorted unique categories."""
        return sorted({c.category for c in self.contracts.values()})

    @property
    def contract_ids(self) -> list[ContractID]:
        """Contract IDs in insertion order."""
        return list(self.contracts.keys())

    def to_panel(self) -> pd.DataFrame:
        """Stack all contracts into one DataFrame indexed by (contract_id, timestamp)."""
        frames = []
        for contract in self.contracts.values():
            df = contract.data.copy()
            df["contract_id"] = contract.contract_id
            df["category"] = contract.category
            frames.append(df)

        if not frames:
            return pd.DataFrame()

        panel = pd.concat(frames, ignore_index=False)
        panel = panel.reset_index()
        panel = panel.set_index(["contract_id", "timestamp"])
        return panel.sort_index()


@dataclass
class AnalyticsResult:
    """Named analytics output for a contract or category."""

    name: str
    contract_id: ContractID | None
    category: Category | None
    data: pd.DataFrame | pd.Series
    metadata: dict[str, Any] = field(default_factory=dict)


class FeatureExtractor(Protocol):
    """Interface for objects that compute features from a contract."""

    def extract(self, data: ContractTimeseries) -> pd.DataFrame:
        """Return the features computed from ``data``."""
        ...
