"""Explicitly launched fake-consult server for the real HTTP disconnect test."""
import os
from pathlib import Path
import sys
import time

if os.getenv("SSE_TRANSPORT_FIXTURE") != "yes":
    raise RuntimeError("This fixture is not an application entrypoint")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.web import app
from app.business import insurance
import uvicorn

gate = Path(os.environ["SSE_TEST_GATE_DIR"])
calls = 0


def consult(body, user, *, event_callback=None, agent_context=None):
    global calls
    calls += 1
    event_callback("tool_start", {"tool": "retrieve_insurance_clause", "status": "started"})
    deadline = time.monotonic() + 10
    while not (gate / "release").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("fixture wait exceeded")
        time.sleep(0.01)
    return {"runId": "transport-fixture-run", "revision": 1,
            "context": body.model_dump(), "answer": f"fixture-completed-{calls}",
            "evidence": [], "state": "WAITING_CLARIFICATION", "clarifications": []}


insurance.consult = consult
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="error", access_log=False))


@app.post("/__fixture_shutdown")
def shutdown():
    server.should_exit = True
    return {"stopping": True}


server.run()
