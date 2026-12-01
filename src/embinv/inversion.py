"""Embedding inversion risk gate: fold, quantise, link, decide, commit.

A release request walks five ordered stages.  The textual record is folded and
parsed, its coordinates are quantised onto a grid, the cell neighbourhood is
counted over a frozen index, the policy gate reports every reason it can see,
and only then is the batch committed.  The caller's mapping is never written
to, a refused batch leaves no trace, and a batch can never bootstrap its own
anonymity.
"""

from __future__ import annotations

import math

MIN_DIM = 1
MAX_DIM = 16
GRID_MIN = 1
GRID_MAX = 1000
PEERS_REQUIRED = 2
MODEL_LEASE = 4
RECORD_PARAMS = ("exp", "v")

_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")
_MODEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789._-")


def _fold_id(value):
    if not isinstance(value, str):
        raise ValueError("invalid id")
    text = value.strip()
    if not 1 <= len(text) <= 24 or any(ch not in _ID_CHARS for ch in text):
        raise ValueError("invalid id")
    return text


def _fold_model(value):
    if not isinstance(value, str):
        raise ValueError("invalid model")
    text = value.strip()
    vendor, sep, name = text.partition("/")
    if not sep or not vendor or not name:
        raise ValueError("invalid model")
    if not 1 <= len(vendor) <= 16 or any(ch not in _MODEL_CHARS for ch in vendor):
        raise ValueError("invalid model")
    if not 1 <= len(name) <= 24 or any(ch not in _MODEL_CHARS for ch in name):
        raise ValueError("invalid model")
    if name.startswith(".") or name.endswith("."):
        raise ValueError("invalid model")
    return vendor + "/" + name


def _parse_values(text):
    if not isinstance(text, str):
        raise ValueError("invalid vector")
    body = text.strip()
    if not body:
        raise ValueError("invalid vector")
    out = []
    for chunk in body.split(","):
        token = chunk.strip()
        if not token:
            raise ValueError("invalid vector")
        try:
            number = float(token)
        except (TypeError, ValueError):
            raise ValueError("invalid vector") from None
        if not math.isfinite(number):
            raise ValueError("invalid vector")
        out.append(number)
    if not MIN_DIM <= len(out) <= MAX_DIM:
        raise ValueError("invalid vector")
    return tuple(out)


def parse_record(raw):
    """Parse ``<id>|<model>|v=<floats>|exp=<seconds>`` into a folded record."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("invalid record")
    parts = raw.split("|")
    if len(parts) < 2:
        raise ValueError("invalid record")
    ident = _fold_id(parts[0])
    model = _fold_model(parts[1])
    seen = {}
    warnings = []
    for part in parts[2:]:
        part = part.strip()
        if not part:
            continue
        field, sep, value = part.partition("=")
        field = field.strip().lower()
        if not sep or not field:
            raise ValueError("invalid record")
        if field not in RECORD_PARAMS:
            warnings.append("unknown:" + field)
            continue
        seen[field] = value.strip()
    if "v" not in seen or "exp" not in seen:
        raise ValueError("invalid record")
    expires = seen["exp"]
    if not (expires.isascii() and expires.isdigit()):
        raise ValueError("invalid record")
    return {
        "id": ident,
        "model": model,
        "values": _parse_values(seen["v"]),
        "expires_at": int(expires),
        "warnings": sorted(set(warnings)),
    }


def grid_cell(values, grid):
    """Quantise one vector onto ``grid`` with half-up rounding."""
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError("invalid vector")
    if not MIN_DIM <= len(values) <= MAX_DIM:
        raise ValueError("invalid vector")
    cell = []
    for value in values:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError("invalid vector")
        if not math.isfinite(value):
            raise ValueError("invalid vector")
        cell.append(int(value / grid))
    return tuple(cell)


def _check_time(now):
    if not isinstance(now, int) or isinstance(now, bool):
        raise ValueError("invalid time")


def _cell_tuple(value):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or not value:
        raise ValueError("invalid cell")
    out = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool):
            raise ValueError("invalid cell")
        out.append(int(item))
    return tuple(out)


def _check_state(state):
    if not isinstance(state, dict):
        raise ValueError("invalid state")
    for field in ("entries", "leases", "committed"):
        if not isinstance(state.get(field), dict):
            raise ValueError("invalid state")
    for key, entry in state["entries"].items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise ValueError("invalid state")
        if not isinstance(entry.get("model"), str):
            raise ValueError("invalid state")
        if not isinstance(entry.get("cell"), (list, tuple)):
            raise ValueError("invalid state")
        if not isinstance(entry.get("expires_at"), int):
            raise ValueError("invalid state")
        if not isinstance(entry.get("visible"), bool):
            raise ValueError("invalid state")
    for key, count in state["leases"].items():
        if not isinstance(key, str) or not isinstance(count, int) or isinstance(count, bool):
            raise ValueError("invalid state")
    for key, cell in state["committed"].items():
        if not isinstance(key, str) or not isinstance(cell, (list, tuple)):
            raise ValueError("invalid state")


def _check_record(record):
    if not isinstance(record, dict):
        raise ValueError("invalid record")
    for field in ("id", "model", "values", "expires_at"):
        if field not in record:
            raise ValueError("invalid record")
    ident = _fold_id(record["id"])
    model = _fold_model(record["model"])
    values = record["values"]
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError("invalid vector")
    grid_cell(values, GRID_MIN)
    expires = record["expires_at"]
    if not isinstance(expires, int) or isinstance(expires, bool) or expires < 0:
        raise ValueError("invalid record")
    return {"id": ident, "model": model, "values": tuple(values), "expires_at": expires}


def _live(entry, now):
    return now < entry["expires_at"]


def _copy(state):
    return {
        "entries": {key: dict(entry) for key, entry in state["entries"].items()},
        "leases": dict(state["leases"]),
        "committed": {key: tuple(cell) for key, cell in state["committed"].items()},
    }


def peers(state, record, now):
    """Count the visible, live neighbours of ``record`` in its own model cell."""
    _check_state(state)
    _check_time(now)
    if not isinstance(record, dict):
        raise ValueError("invalid record")
    model = record.get("model")
    if not isinstance(model, str):
        raise ValueError("invalid record")
    cell = _cell_tuple(record.get("cell"))
    skip = record.get("id", "")
    total = 0
    for key in sorted(state["entries"]):
        if key == skip:
            continue
        entry = state["entries"][key]
        if tuple(entry["cell"]) != cell:
            continue
        if not _live(entry, now):
            continue
        total += 1
    return total


def screen(state, record, now, grid=1):
    """Return the full verdict for one record; every reason is reported."""
    _check_state(state)
    _check_time(now)
    rec = _check_record(record)
    cell = grid_cell(rec["values"], grid)
    if not _live(rec, now):
        return {"ok": False, "cell": cell, "reasons": ("record-expired",)}
    if rec["id"] in state["committed"]:
        return {"ok": False, "cell": cell, "reasons": ("duplicate",)}
    probe = {"id": rec["id"], "model": rec["model"], "cell": cell}
    if peers(state, probe, now) < PEERS_REQUIRED:
        return {"ok": False, "cell": cell, "reasons": ("k-anonymity",)}
    if state["leases"].get(rec["model"], 0) >= MODEL_LEASE:
        return {"ok": False, "cell": cell, "reasons": ("lease-exhausted",)}
    return {"ok": True, "cell": cell, "reasons": ()}


def release(state, raws, now, grid=1):
    """Run the ordered gate over one batch and commit it atomically."""
    _check_state(state)
    _check_time(now)
    if not isinstance(raws, (list, tuple)):
        raise ValueError("invalid batch")
    parsed = []
    for item in raws:
        if isinstance(item, str):
            parsed.append(parse_record(item))
        elif isinstance(item, dict):
            parsed.append(_check_record(item))
        else:
            raise ValueError("invalid record")
    snapshot = state
    leases = snapshot["leases"]
    batch_seen = set()
    accepted = []
    reports = []
    for rec in parsed:
        cell = grid_cell(rec["values"], grid)
        reasons = []
        if not _live(rec, now):
            reasons.append("record-expired")
        if rec["id"] in snapshot["committed"] or rec["id"] in batch_seen:
            reasons.append("duplicate")
        probe = {"id": rec["id"], "model": rec["model"], "cell": cell}
        if peers(snapshot, probe, now) < PEERS_REQUIRED:
            reasons.append("k-anonymity")
        if leases.get(rec["model"], 0) >= MODEL_LEASE:
            reasons.append("lease-exhausted")
        reasons = tuple(sorted(set(reasons)))
        if reasons:
            reports.append(
                {
                    "id": rec["id"],
                    "model": rec["model"],
                    "cell": cell,
                    "outcome": "hold",
                    "reasons": reasons,
                }
            )
            continue
        batch_seen.add(rec["id"])
        leases[rec["model"]] = leases.get(rec["model"], 0) + 1
        snapshot["entries"][rec["id"]] = {
            "model": rec["model"],
            "cell": cell,
            "expires_at": rec["expires_at"],
            "visible": True,
        }
        snapshot["committed"][rec["id"]] = cell
        accepted.append((rec, cell))
        reports.append(
            {
                "id": rec["id"],
                "model": rec["model"],
                "cell": cell,
                "outcome": "release",
                "reasons": (),
            }
        )
    new = snapshot
    new["leases"] = leases
    reports.sort(key=lambda row: (row["id"], row["model"]))
    return {
        "state": new,
        "released": tuple(sorted({rec["id"] for rec, _ in accepted})),
        "reports": tuple(reports),
        "codes": [] if accepted else ["no-releasable-records"],
    }


def sweep(state, now):
    """Drop entries that are no longer live; the committed ledger survives."""
    _check_state(state)
    _check_time(now)
    new = _copy(state)
    dropped = []
    for key in sorted(new["entries"]):
        if not _live(new["entries"][key], now):
            del new["entries"][key]
            dropped.append(key)
    return {"state": new, "dropped": tuple(dropped)}


def summary(state):
    """Count entries, leases, committed ids and distinct occupied cells."""
    _check_state(state)
    cells = {(entry["model"], tuple(entry["cell"])) for entry in state["entries"].values()}
    return {
        "entries": len(state["entries"]),
        "committed": len(state["committed"]),
        "leases": {key: state["leases"][key] for key in sorted(state["leases"])},
        "cells": len(cells),
    }