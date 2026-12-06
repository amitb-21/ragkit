"""Per-question timing of the pipeline's stages. OpenTelemetry export comes with step 6.3."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

Clock = Callable[[], float]  # seconds


class Trace:
    """The spans of one question."""

    def __init__(self, trace_id: str, clock: Clock) -> None:
        self.trace_id = trace_id
        self._clock = clock
        self._timings: dict[str, float] = {}

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Time a stage, also one that fails. Spans with the same name add up."""
        started = self._clock()
        try:
            yield
        finally:
            elapsed = (self._clock() - started) * 1000
            self._timings[name] = self._timings.get(name, 0.0) + elapsed

    def timings_ms(self) -> dict[str, float]:
        """Milliseconds per stage, in the order the stages first ran."""
        return dict(self._timings)


class Tracer:
    """Starts one :class:`Trace` per question, so that concurrent questions never share one."""

    def __init__(self, clock: Clock = time.perf_counter) -> None:
        self._clock = clock

    def trace(self) -> Trace:
        return Trace(uuid.uuid4().hex, self._clock)
