"""Short, durable request reservations shared by both roles and nested RAG HTTP calls."""

import json
import threading
import time
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    insert,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError


class UsageLimit(RuntimeError):
    pass


metadata = MetaData()
usage_table = Table(
    "insurance_agent_usage",
    metadata,
    Column("request_key", String(128), primary_key=True),
    Column("revision", Integer, nullable=False),
    Column("payload_json", Text, nullable=False),
)
_SETUP_LOCK = threading.Lock()


class UsageLedger:
    """Counters are committed before an attempted operation, including errors and crashes.

    A process can die between reservation and HTTP dispatch, so reservations are a
    conservative upper bound on sent requests. Provider audit logs retain outcomes.
    A new role, reconnect or repeated request cannot reset this request's limits.
    """

    def __init__(
        self,
        engine,
        key,
        *,
        max_chat=8,
        max_tools=8,
        max_embedding=8,
        max_rerank=8,
        max_provider=24,
        seconds=180,
    ):
        self.engine, self.key = engine, key
        self.limits = {
            "chatCalls": max_chat,
            "toolCalls": max_tools,
            "embeddingRequests": max_embedding,
            "rerankRequests": max_rerank,
            "providerRequests": max_provider,
        }
        maxima = {
            "chatCalls": 8,
            "toolCalls": 8,
            "embeddingRequests": 8,
            "rerankRequests": 8,
            "providerRequests": 24,
        }
        if (
            any(
                type(v) is not int or not 1 <= v <= maxima[k]
                for k, v in self.limits.items()
            )
            or not 0 < seconds <= 600
        ):
            raise ValueError("Invalid insurance usage limits")
        with _SETUP_LOCK:
            usage_table.create(engine, checkfirst=True)
        initial = {
            "limits": self.limits,
            "expiresAt": time.time() + seconds,
            "createdAt": datetime.now(UTC).isoformat(),
            "counts": {k: 0 for k in (*self.limits, "chatRequests")},
            "roles": {
                r: {"modelCalls": 0, "toolCalls": 0} for r in ("advisor", "verifier")
            },
        }
        try:
            with engine.begin() as connection:
                connection.execute(
                    insert(usage_table).values(
                        request_key=key, revision=0, payload_json=json.dumps(initial)
                    )
                )
        except IntegrityError:
            pass
        saved = self.snapshot()
        if saved["limits"] != self.limits:
            raise UsageLimit("Existing request budget cannot be changed on resume")

    def _read(self, connection):
        row = (
            connection.execute(
                select(usage_table).where(usage_table.c.request_key == self.key)
            )
            .mappings()
            .one()
        )
        return row, json.loads(row["payload_json"])

    def snapshot(self):
        with self.engine.connect() as connection:
            return self._read(connection)[1]

    def check(self):
        if time.time() >= self.snapshot()["expiresAt"]:
            raise UsageLimit("Shared insurance execution deadline exceeded")

    def reserve(self, kind, role):
        if kind not in {
            "chatCalls",
            "toolCalls",
            "chatRequests",
            "embeddingRequests",
            "rerankRequests",
        }:
            raise ValueError("Unknown insurance usage operation")
        if role not in {"advisor", "verifier"}:
            raise ValueError("Unknown insurance role")
        for _ in range(10):
            with self.engine.begin() as connection:
                row, saved = self._read(connection)
                if time.time() >= saved["expiresAt"]:
                    raise UsageLimit("Shared insurance execution deadline exceeded")
                counts, limits = saved["counts"], saved["limits"]
                if kind in limits and counts[kind] >= limits[kind]:
                    raise UsageLimit("Shared insurance " + kind + " exhausted")
                provider = kind.endswith("Requests")
                if (
                    provider
                    and counts["providerRequests"] >= limits["providerRequests"]
                ):
                    raise UsageLimit("Shared insurance providerRequests exhausted")
                counts[kind] += 1
                if provider:
                    counts["providerRequests"] += 1
                if kind in {"chatCalls", "toolCalls"}:
                    saved["roles"][role][
                        "modelCalls" if kind == "chatCalls" else "toolCalls"
                    ] += 1
                changed = connection.execute(
                    update(usage_table)
                    .where(
                        usage_table.c.request_key == self.key,
                        usage_table.c.revision == row["revision"],
                    )
                    .values(
                        revision=row["revision"] + 1, payload_json=json.dumps(saved)
                    )
                ).rowcount
                if changed:
                    return
        raise UsageLimit("Could not reserve request budget concurrently")

    def provider_observer(self, role):
        def observe(operation):
            kind = {
                "completions": "chatRequests",
                "embeddings": "embeddingRequests",
                "text-rerank": "rerankRequests",
            }.get(operation)
            if kind is None:
                raise UsageLimit("Unaccounted provider operation is forbidden")
            self.reserve(kind, role)

        return observe

    def public(self):
        saved = self.snapshot()
        return {
            **saved["counts"],
            **{"max" + k[0].upper() + k[1:]: v for k, v in saved["limits"].items()},
            "counting": "durable-before-dispatch-reservations",
        }
