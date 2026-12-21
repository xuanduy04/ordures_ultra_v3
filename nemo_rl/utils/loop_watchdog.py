import asyncio
import faulthandler
import os
import sys
import time
from typing import Any, Optional

# How often the event loop ticks the watchdog
LOOP_TICK_INTERVAL_S = 2.0
# A tick that arrives this late is printed as a blocked event loop
LOOP_LAG_REPORT_THRESHOLD_S = 10.0
# While the event loop does not tick, the stacks of all threads are dumped every this many seconds
LOOP_STALL_DUMP_TIMEOUT_S = 120.0

G_WATCHDOG_NAME: Optional[str] = None
G_TICK_HANDLE: Optional[Any] = None
G_LAST_TICK_TIME = 0.0
G_MAX_LOOP_LAG_S = 0.0


def _tick() -> None:
    """Record how late this tick is, re-arm the stack dump and schedule the next tick."""
    global G_TICK_HANDLE, G_LAST_TICK_TIME, G_MAX_LOOP_LAG_S

    now = time.monotonic()
    lag = now - G_LAST_TICK_TIME - LOOP_TICK_INTERVAL_S
    G_LAST_TICK_TIME = now
    G_MAX_LOOP_LAG_S = max(G_MAX_LOOP_LAG_S, lag)
    if lag > LOOP_LAG_REPORT_THRESHOLD_S:
        print(f"[loop_watchdog {G_WATCHDOG_NAME} pid={os.getpid()}] event loop was blocked for {lag:.1f}s", flush=True)

    # Re-armed by every tick, so the stacks are only dumped once the event loop stops running. The dump is written by a
    # C thread that does not need the GIL, so it also shows a loop stuck inside a call that never releases it.
    try:
        faulthandler.dump_traceback_later(LOOP_STALL_DUMP_TIMEOUT_S, repeat=True, file=sys.stderr)
    except Exception:
        # stderr without a file descriptor: the lag report above still works
        pass

    G_TICK_HANDLE = asyncio.get_running_loop().call_later(
        LOOP_TICK_INTERVAL_S,
        _tick,  # pyrefly: ignore[bad-argument-type]  pyrefly rejects every callback without arguments here
    )


def start_loop_watchdog(name: str) -> None:
    """Watch the running event loop of this process for stalls.

    While the event loop runs, nothing is printed. When it stops running (a blocking call, a deadlock), the stacks of
    all threads are dumped to stderr every LOOP_STALL_DUMP_TIMEOUT_S, and once it runs again the time it was blocked is
    printed. Must be called from the event loop to watch. Calling it again while it runs is a no-op.

    This owns the process-wide faulthandler.dump_traceback_later timer, so it must not be started in a process that uses
    that timer for something else (the training driver does).

    Args:
        name: Shown in the printed lines.
    """
    global G_WATCHDOG_NAME, G_LAST_TICK_TIME

    if G_TICK_HANDLE is not None:
        return

    G_WATCHDOG_NAME = name
    G_LAST_TICK_TIME = time.monotonic() - LOOP_TICK_INTERVAL_S
    _tick()


def stop_loop_watchdog() -> None:
    """Stop the watchdog started by start_loop_watchdog, if any."""
    global G_TICK_HANDLE

    if G_TICK_HANDLE is None:
        return

    G_TICK_HANDLE.cancel()
    G_TICK_HANDLE = None
    faulthandler.cancel_dump_traceback_later()


def pop_max_loop_lag_s() -> float:
    """Return the longest time the watched event loop was blocked since the previous call, and reset it.

    Returns:
        Seconds, 0.0 if the loop was never late or is not watched.
    """
    global G_MAX_LOOP_LAG_S

    max_loop_lag_s = G_MAX_LOOP_LAG_S
    G_MAX_LOOP_LAG_S = 0.0
    return max(max_loop_lag_s, 0.0)
