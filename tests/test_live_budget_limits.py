"""Offline checks for the live evaluation runner."""
import pytest

from evaluation import live_budget


def test_request_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(live_budget, "PATH", tmp_path / "budget.sqlite")
    live_budget.initialize()
    for _ in range(60):
        live_budget.reserve("test", "offline")
    with pytest.raises(RuntimeError, match="Budget exhausted"):
        live_budget.reserve("test", "offline")
    assert live_budget.summary()["requests"] == 60
