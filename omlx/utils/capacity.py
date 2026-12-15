# SPDX-License-Identifier: Apache-2.0
"""Adaptive duty-cycle pacing and macOS Darwin thread QoS control for quiet inference.

Ported from lookatmyquant's CapacityController: a single 20..100% capacity knob
(in 10% steps) controls proportional GPU/memory-bandwidth duty-cycle pacing
between prefill chunks and decode steps, switches the inference thread to
macOS QOS_CLASS_UTILITY (E-core friendly) below 100%, caps prefill chunk bursts
for UI responsiveness, and wakes any sleeping worker immediately on live updates
or request cancellation. At 100%, pacing is a zero-overhead no-op.
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Any, Callable

MIN_CAPACITY = 20
MAX_CAPACITY = 100
CAPACITY_STEP = 10
DEFAULT_CAPACITY = 100
VALID_CAPACITIES: tuple[int, ...] = tuple(
    range(MIN_CAPACITY, MAX_CAPACITY + 1, CAPACITY_STEP)
)
MAX_SINGLE_PAUSE_S = 15.0
# Minimum pause and active-burst thresholds when accumulating rapid decode steps
# so macOS Darwin timer coalescing on QOS_CLASS_UTILITY threads (~15-50ms) and
# single-cycle GPU cold-wake P-state drops do not over-throttle decode.
MIN_PAUSE_S = 0.06
MIN_ACTIVE_S = 0.06

# macOS Darwin <sys/qos.h> constants (pthread_set_qos_class_self_np).
_QOS_CLASS_USER_INITIATED = 0x19
_QOS_CLASS_UTILITY = 0x11

_TLS = threading.local()
_PTHREAD_SET_QOS: Any = None
_PTHREAD_QOS_CHECKED = False


def _load_pthread_set_qos() -> Any:
    global _PTHREAD_SET_QOS, _PTHREAD_QOS_CHECKED
    if _PTHREAD_QOS_CHECKED:
        return _PTHREAD_SET_QOS
    _PTHREAD_QOS_CHECKED = True
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        fn = lib.pthread_set_qos_class_self_np
        fn.argtypes = [ctypes.c_uint, ctypes.c_int]
        fn.restype = ctypes.c_int
        _PTHREAD_SET_QOS = fn
    except Exception:
        _PTHREAD_SET_QOS = None
    return _PTHREAD_SET_QOS


def set_thread_qos(low_priority: bool) -> bool:
    """Switch the current thread between macOS Utility (E-core friendly) and User-Initiated QoS."""
    fn = _load_pthread_set_qos()
    if fn is None:
        return False
    qos = _QOS_CLASS_UTILITY if low_priority else _QOS_CLASS_USER_INITIATED
    try:
        return int(fn(qos, 0)) == 0
    except Exception:
        return False


def normalize_capacity(value: Any) -> int:
    """Strictly validate a capacity percentage in 20..100 (10% steps)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"capacity must be an integer between {MIN_CAPACITY} and {MAX_CAPACITY} "
            f"in {CAPACITY_STEP}% steps"
        )
    if value < MIN_CAPACITY or value > MAX_CAPACITY or value % CAPACITY_STEP != 0:
        raise ValueError(
            f"capacity must be an integer between {MIN_CAPACITY} and {MAX_CAPACITY} "
            f"in {CAPACITY_STEP}% steps"
        )
    return value


def snap_capacity(value: Any, default: int = DEFAULT_CAPACITY) -> int:
    """Defensively clamp and snap a configured capacity value to the nearest valid 10% step."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:  # NaN
        return default
    clamped = max(float(MIN_CAPACITY), min(float(MAX_CAPACITY), num))
    snapped = int(round(clamped / CAPACITY_STEP)) * CAPACITY_STEP
    return max(MIN_CAPACITY, min(MAX_CAPACITY, snapped))


class CapacityController:
    """Thread-safe duty-cycle pacer with instant wakeup on live capacity updates."""

    def __init__(
        self,
        initial: int = DEFAULT_CAPACITY,
        *,
        max_pause_s: float = MAX_SINGLE_PAUSE_S,
        poll_s: float = 0.25,
        min_pause_s: float = MIN_PAUSE_S,
        min_active_s: float = MIN_ACTIVE_S,
    ) -> None:
        self._cond = threading.Condition()
        self._capacity: int = normalize_capacity(initial)
        self._generation: int = 0
        self._max_pause_s: float = max(0.0, float(max_pause_s))
        self._poll_s: float = max(0.01, float(poll_s))
        self._min_pause_s: float = max(0.0, float(min_pause_s))
        self._min_active_s: float = max(0.0, float(min_active_s))

    @property
    def capacity(self) -> int:
        return self._capacity

    def set_capacity(self, value: int) -> int:
        """Update target capacity (20..100 in 10% steps) and wake any sleeping worker immediately."""
        cap = normalize_capacity(value)
        with self._cond:
            if cap != self._capacity:
                self._capacity = cap
                self._generation += 1
                self._cond.notify_all()
        return cap

    def wake(self) -> None:
        """Wake any worker sleeping inside ``pace`` (e.g. on request abort)."""
        with self._cond:
            self._generation += 1
            self._cond.notify_all()

    def apply_qos(self) -> None:
        """Apply Darwin QoS for the current capacity only when the priority class changes."""
        want_low = self._capacity < MAX_CAPACITY
        cur_low = getattr(_TLS, "qos_low", None)
        if cur_low is want_low:
            return
        set_thread_qos(want_low)
        _TLS.qos_low = want_low

    def prefill_chunk_cap(self) -> int | None:
        """Softly bound prefill chunk size below 100% so GPU bursts stay short and UI stays snappy."""
        cap = self._capacity
        if cap >= MAX_CAPACITY:
            return None
        if cap <= 30:
            return 512
        if cap <= 60:
            return 1024
        return 2048

    def pace(
        self,
        active_s: float,
        *,
        sync_fn: Callable[[], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        accumulate: bool = False,
    ) -> float:
        """Sleep proportionally to active_s to hold the configured duty cycle; wakes on live updates.

        When ``accumulate=True`` (used for rapid decode steps), small pause targets
        are batched until both ``min_pause_s`` and ``min_active_s`` are met, and any
        macOS timer-coalescing oversleep is credited against future steps so the
        long-run duty cycle stays accurate without single-cycle GPU cold-wake thrash.
        """
        cap = self._capacity
        self.apply_qos()
        if cap >= MAX_CAPACITY or active_s <= 0.0:
            if accumulate:
                _TLS.idle_debt = 0.0
                _TLS.active_acc = 0.0
            return 0.0

        now = time.monotonic()
        if accumulate:
            gen_seen = getattr(_TLS, "debt_gen", -1)
            last_t = getattr(_TLS, "debt_last_t", 0.0)
            if gen_seen != self._generation or (now - last_t) > 0.5:
                debt = 0.0
                active_acc = 0.0
            else:
                debt = getattr(_TLS, "idle_debt", 0.0)
                active_acc = getattr(_TLS, "active_acc", 0.0)
            debt += active_s * (100 - cap) / cap
            active_acc += active_s
            _TLS.debt_gen = self._generation
            _TLS.debt_last_t = now
            if debt < self._min_pause_s or active_acc < self._min_active_s:
                _TLS.idle_debt = debt
                _TLS.active_acc = active_acc
                return 0.0
            base_active_s = debt * cap / (100 - cap)
        else:
            base_active_s = active_s

        if sync_fn is not None:
            sync_fn()
        start = time.monotonic()
        while True:
            with self._cond:
                cap = self._capacity
                gen = self._generation
            self.apply_qos()
            if cap >= MAX_CAPACITY:
                break
            target = min(self._max_pause_s, base_active_s * (100 - cap) / cap)
            slept = time.monotonic() - start
            remaining = target - slept
            if remaining <= 0.0005:
                break
            if cancel_check is not None and cancel_check():
                break
            wait_s = min(remaining, self._poll_s)
            with self._cond:
                if self._generation == gen:
                    self._cond.wait(timeout=wait_s)
        total_slept = time.monotonic() - start
        if accumulate:
            if self._capacity >= MAX_CAPACITY:
                _TLS.idle_debt = 0.0
            else:
                # Credit any timer-coalescing oversleep against upcoming cycles.
                _TLS.idle_debt = max(-0.25, debt - total_slept)
            _TLS.active_acc = 0.0
            _TLS.debt_last_t = time.monotonic()
        return total_slept


_GLOBAL_CONTROLLER = CapacityController(DEFAULT_CAPACITY)


def get_capacity_controller() -> CapacityController:
    """Return the process-wide CapacityController singleton."""
    return _GLOBAL_CONTROLLER


__all__ = [
    "CAPACITY_STEP",
    "CapacityController",
    "DEFAULT_CAPACITY",
    "MAX_CAPACITY",
    "MAX_SINGLE_PAUSE_S",
    "MIN_ACTIVE_S",
    "MIN_CAPACITY",
    "MIN_PAUSE_S",
    "VALID_CAPACITIES",
    "get_capacity_controller",
    "normalize_capacity",
    "set_thread_qos",
    "snap_capacity",
]
