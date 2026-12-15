"""Resource and throughput measurement: CPU / RAM / RSS (psutil), latency percentiles, event rates."""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections import deque
from typing import Callable, Optional

import psutil

__all__ = ["RateMeter", "LatencyStats", "HealthMonitor"]


class RateMeter:
    """Events per second over a sliding window of 1-second buckets."""

    def __init__(self, window_s: int = 10, clock: Callable[[], float] = time.time) -> None:
        self.window = max(1, int(window_s))
        self.clock = clock
        self._buckets: deque[list] = deque()  # [second, count]
        self.total = 0

    def add(self, n: int = 1, now: Optional[float] = None) -> None:
        sec = int(now if now is not None else self.clock())
        if self._buckets and self._buckets[-1][0] == sec:
            self._buckets[-1][1] += n
        else:
            self._buckets.append([sec, n])
            self._prune(sec)
        self.total += n

    def _prune(self, sec: int) -> None:
        while self._buckets and self._buckets[0][0] <= sec - self.window:
            self._buckets.popleft()

    def rate(self, now: Optional[float] = None) -> float:
        t = now if now is not None else self.clock()
        sec = int(t)
        self._prune(sec)
        n = sum(c for s, c in self._buckets if s < sec)  # completed seconds only
        span = min(self.window - 1, max(sec - self._buckets[0][0], 0)) if self._buckets else 0
        return n / span if span > 0 else 0.0


class LatencyStats:
    """Rolling sample of latencies (milliseconds)."""

    def __init__(self, maxlen: int = 5000) -> None:
        self._d: deque[float] = deque(maxlen=maxlen)

    def add(self, ms: float) -> None:
        if math.isfinite(ms):
            self._d.append(ms)

    def __len__(self) -> int:
        return len(self._d)

    def recent_median(self, n: int = 9) -> Optional[float]:
        """Median of the last ``n`` samples (``None`` without samples).

        Robust against a single outlier (e.g. one event with a skewed source clock).
        """
        if not self._d:
            return None
        k = max(1, int(n))
        v = sorted(itertools.islice(reversed(self._d), k))
        m = len(v)
        return v[m // 2] if m % 2 else (v[m // 2 - 1] + v[m // 2]) / 2.0

    def summary(self) -> dict:
        if not self._d:
            return {"avg": None, "p50": None, "p95": None, "max": None, "n": 0}
        v = sorted(self._d)
        n = len(v)

        def pct(p: float) -> float:
            k = min(n - 1, max(0, int(math.ceil(p / 100.0 * n)) - 1))
            return v[k]

        return {"avg": sum(v) / n, "p50": pct(50), "p95": pct(95), "max": v[-1], "n": n}


class HealthMonitor:
    """Process / host resource sampling (cached for ``min_interval_s``)."""

    def __init__(self, min_interval_s: float = 0.5) -> None:
        self.proc = psutil.Process()
        self.min_interval = min_interval_s
        self._lock = threading.Lock()
        self._last: Optional[dict] = None
        self._last_t = 0.0
        self.started = time.time()
        psutil.cpu_percent(None)
        self.proc.cpu_percent(None)

    def sample(self) -> dict:
        with self._lock:
            now = time.monotonic()
            if self._last is not None and now - self._last_t < self.min_interval:
                return dict(self._last)
            vm = psutil.virtual_memory()
            d = {
                "cpu_pct": psutil.cpu_percent(None),
                "process_cpu_pct": self.proc.cpu_percent(None),
                "ram_pct": vm.percent,
                "process_rss_mb": self.proc.memory_info().rss / (1024 * 1024),
                "cpu_count": psutil.cpu_count() or 1,
                "uptime_s": time.time() - self.started,
            }
            self._last, self._last_t = d, now
            return dict(d)
