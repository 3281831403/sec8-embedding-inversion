"""Public smoke tests for the embedding inversion gate."""

from __future__ import annotations

import copy

import pytest

from embinv import grid_cell, parse_record, peers, release, screen, summary, sweep


def _entry(model, cell, expires_at, visible=True):
    return {"model": model, "cell": cell, "expires_at": expires_at, "visible": visible}


def _state(entries=None, leases=None, committed=None):
    return {
        "entries": dict(entries or {}),
        "leases": dict(leases or {}),
        "committed": dict(committed or {}),
    }


def test_record_folding_and_grid_rounding() -> None:
    record = parse_record("  AB-1 | Acme/Text-Embed | v=0.51,-0.49 | exp=1700 | zz=1 ")
    assert record["id"] == "ab-1"
    assert record["model"] == "acme/text-embed"
    assert record["values"] == (0.51, -0.49)
    assert record["expires_at"] == 1700
    assert record["warnings"] == ["unknown:zz"]
    assert grid_cell((0.5, 1.49, -0.5), 1) == (1, 1, 0)
    assert grid_cell((0.4, -0.6), 1) == (0, -1)
    with pytest.raises(ValueError):
        grid_cell((0.5,), 0)
    with pytest.raises(ValueError):
        grid_cell((0.5,), 1001)


def test_duplicate_fields_keep_the_first_value() -> None:
    record = parse_record("vec-1|acme/text|v=1|v=2,3|exp=1700|exp=1800")
    assert record["values"] == (1.0,)
    assert record["expires_at"] == 1700
    assert record["warnings"] == ["duplicate:exp", "duplicate:v"]


def test_peer_counts_are_model_scoped_and_visibility_aware() -> None:
    state = _state(
        {
            "e1": _entry("acme/text", (1, 0), 1800),
            "e2": _entry("acme/text", (1, 0), 1800),
            "e3": _entry("other/text", (1, 0), 1800),
            "e4": _entry("acme/text", (1, 0), 1800, visible=False),
            "e5": _entry("acme/text", (1, 0), 1600),
            "e6": _entry("acme/text", (2, 0), 1800),
        }
    )
    probe = {"id": "e9", "model": "acme/text", "cell": (1, 0)}
    assert peers(state, probe, 1600) == 2
    assert peers(state, probe, 1700) == 2
    assert peers(state, probe, 1800) == 0


def test_screening_reports_every_reason_in_order() -> None:
    state = _state(
        {"e1": _entry("acme/text", (1, 0), 1800)},
        leases={"acme/text": 4},
        committed={"done": (1, 0)},
    )
    record = {"id": "done", "model": "acme/text", "values": (1.0, 0.0), "expires_at": 1700}
    verdict = screen(state, record, 1700)
    assert verdict == {
        "ok": False,
        "cell": (1, 0),
        "reasons": ("duplicate", "k-anonymity", "lease-exhausted", "record-expired"),
    }


def test_release_is_atomic_and_leaves_the_input_untouched() -> None:
    state = _state(
        {
            "p1": _entry("acme/text", (0, 0), 1800),
            "p2": _entry("acme/text", (0, 0), 1800),
        }
    )
    before = copy.deepcopy(state)
    batch = ["new-1|acme/text|v=0.2,0.1|exp=1800", "new-2|acme/text|v=0.3,0.1|exp=1800"]
    with pytest.raises(ValueError):
        release(state, batch + ["broken"], 1700)
    assert state == before
    result = release(state, batch, 1700)
    assert result["released"] == ("new-1", "new-2")
    assert result["state"] is not state
    assert state == before
    assert summary(state)["entries"] == 2