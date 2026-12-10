"""Bounded, ephemeral SSE delivery; durable results live in the chat tables.

The worker deliberately outlives a dropped connection. Dropping an HTTP response
cannot undo an already sent provider request, so cancelling it would make retries
ambiguous. Progress can be coalesced; the terminal result is never lost to a full
queue. No unvalidated model text is emitted here.
"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from threading import BoundedSemaphore, Event

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

MAX_WORKERS = 4
_slots = BoundedSemaphore(MAX_WORKERS)
_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="insurance-sse")
_PROGRESS_KEYS = {"stage", "node", "tool", "status", "step", "count", "round", "attempt", "evidenceCount", "agent", "from", "to", "verdict"}


def reserve_worker():
    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "咨询任务已满，请稍后重试", headers={"Retry-After": "2"})


def release_worker():
    _slots.release()


def encode_event(name, data, sequence):
    return f"id: {sequence}\nevent: {name}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


class EventChannel:
    def __init__(self, capacity=64):
        self.events = Queue(maxsize=capacity)
        self.finished = Event()
        self.detached = Event()
        self.terminal = None

    def emit(self, name, data):
        if self.detached.is_set():
            return
        # Callbacks can only report bounded execution metadata. In particular,
        # tool arguments, raw provider content and prompts never reach the UI.
        safe = {
            key: value[:120] if isinstance(value, str) else value
            for key, value in data.items()
            if key in _PROGRESS_KEYS and isinstance(value, (str, int, float, bool))
        }
        stages = {"model_start": "model", "model_done": "model",
                  "checkpoint_resumed": "checkpoint", "validation_start": "validation",
                  "agent_handoff": "handoff", "clause_review": "clause_review"}
        if name in stages:
            safe.update(stage=stages[name], status=name)
        if not safe:
            return
        event = "tool" if name in {"tool", "tool_start", "tool_end", "tool_done", "tool_checkpointed"} else "progress"
        try:
            self.events.put_nowait((event, safe))
        except Full:
            # A slow reader must not keep the database claim or provider worker.
            try:
                self.events.get_nowait()
            except Empty:
                pass
            try:
                self.events.put_nowait((event, safe))
            except Full:
                pass

    async def stream(self):
        sequence = 0
        idle_since = asyncio.get_running_loop().time()
        try:
            sequence += 1
            yield encode_event("accepted", {"status": "running"}, sequence)
            while True:
                try:
                    name, data = self.events.get_nowait()
                except Empty:
                    if self.finished.is_set():
                        break
                    if asyncio.get_running_loop().time() - idle_since >= 10:
                        yield ": keep-alive\n\n"
                        idle_since = asyncio.get_running_loop().time()
                    await asyncio.sleep(0.025)
                    continue
                sequence += 1
                yield encode_event(name, data, sequence)
                idle_since = asyncio.get_running_loop().time()
            name, data = self.terminal
            sequence += 1
            yield encode_event(name, data, sequence)
            sequence += 1
            yield encode_event("done", {"status": "completed" if name == "result" else "failed"}, sequence)
        finally:
            self.detached.set()


def response(work=None, *, cached=None):
    channel = EventChannel()
    if cached is not None:
        channel.terminal = ("result", cached)
        channel.finished.set()
    else:
        def worker():
            try:
                result = work(channel.emit)
                channel.terminal = ("result", result)
            except Exception:
                # Detailed exceptions remain server side. Neither provider URLs,
                # headers nor unvalidated generated content belong in SSE errors.
                channel.terminal = ("error", {"message": "本次咨询未完成，请重新加载会话查看状态；不要自动重复发送。"})
            finally:
                channel.finished.set()
                release_worker()

        try:
            _executor.submit(worker)
        except BaseException:
            release_worker()
            raise
    return StreamingResponse(
        channel.stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
