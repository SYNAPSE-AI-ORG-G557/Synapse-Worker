# src/tasks/loop.py
from __future__ import annotations

import asyncio
from threading import Thread
from typing import Coroutine, Any, Optional
from celery.signals import worker_process_init, worker_process_shutdown

_loop: Optional[asyncio.AbstractEventLoop] = None
_thread: Optional[Thread] = None


def _start_loop_thread() -> None:
    """Create a fresh event loop bound to a dedicated thread (per worker process)."""
    global _loop, _thread
    if _loop is not None and _loop.is_running():
        return

    _loop = asyncio.new_event_loop()

    def _runner():
        asyncio.set_event_loop(_loop)  # type: ignore[arg-type]
        _loop.run_forever()  # type: ignore[union-attr]

    _thread = Thread(target=_runner, name="celery-asyncio-loop", daemon=True)
    _thread.start()


def _stop_loop_thread() -> None:
    global _loop, _thread
    if _loop is not None and _loop.is_running():
        _loop.call_soon_threadsafe(_loop.stop)
    if _thread is not None and _thread.is_alive():
        _thread.join(timeout=2.0)
    _loop = None
    _thread = None


@worker_process_init.connect(weak=False)
def _on_worker_fork(**_):
    # Each worker process gets its own loop thread.
    _start_loop_thread()


@worker_process_shutdown.connect(weak=False)
def _on_worker_shutdown(**_):
    _stop_loop_thread()


def run(coro: Coroutine[Any, Any, Any]) -> Any:
    """
    Run an async coroutine on the worker's persistent loop and return its result.
    Synchronous call (blocks current worker process thread until done).
    """
    if _loop is None or not _loop.is_running():
        _start_loop_thread()
    assert _loop is not None
    future = asyncio.run_coroutine_threadsafe(coro, _loop)
    return future.result()
