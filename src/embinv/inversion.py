"""Embedding inversion risk gate: fold, quantise, link, decide, commit.

A release request walks five ordered stages.  The textual record is folded and
parsed, its coordinates are quantised onto a grid, the cell neighbourhood is
counted over a frozen pre-batch index, the policy gate reports every reason it
can see, and only then is the batch committed.  The caller's mapping is never
written to, a refused batch leaves no trace, and a batch can never bootstrap
its own anonymity.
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

_ID_MAX_LEN = 24
_VENDOR_MAX_LEN = 16
_MODEL_NAME_MAX_LEN = 24

_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_-")
_MODEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789._-")


def _fold_id(value):
    """Trim surrounding whitespace and fold an id to lower case."""
    if not isinstance(value, str):
        raise ValueError("invalid id")
    text = value.strip().lower()
    if not 1 <= len(text) <= _ID_MAX_LEN:
        raise ValueError("invalid id")
    if any(ch not in _ID_CHARS for ch in text):
        raise ValueError("invalid id")
    return text


def _fold_model(value):
    """Fold a ``vendor/name`` model family; each segment is length bounded."""
    if not isinstance(value, str):
        raise ValueError("invalid model")
    text = value.strip().lower()
    vendor, sep, name = text.partition("/")
    if not sep or not vendor or not name:
        raise ValueError("invalid model")
    if not 1 <= len(vendor) <= _VENDOR_MAX_LEN:
        raise ValueError("invalid model")
    if any(ch not in _MODEL_CHARS for ch in vendor):
        raise ValueError("invalid model")
    if not 1 <= len(name) <= _MODEL_NAME_MAX_LEN:
        raise ValueError("invalid model")
    if any(ch not in _MODEL_CHARS for ch in name):
        raise ValueError("invalid model")
    if name.startswith(".") or name.endswith("."):
        raise ValueError("invalid model")
    return vendor + "/" + name


def _family_key(model):
    """Canonical comparison key for a model family (trim + lower case)."""
    if not isinstance(model, str):
        raise ValueError("invalid model")
    return model.strip().lower()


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
    """Parse ``<id>|<model>|v=<floats>|exp=<seconds>`` into a folded record.

    Repeated fields keep the *first* value and add a ``duplicate:<name>``
    warning; unknown fields add an ``unknown:<name>`` warning.  Warnings are
    de-duplicated and returned in ascending order, independent of input order.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("invalid record")
    parts = raw.split("|")
    if len(parts) < 2:
        raise ValueError("invalid record")
    ident = _fold_id(parts[0])
    model = _fold_model(parts[1])

    values_text = None
    expires_text = None
    seen_fields = set()
    warnings = []
    for part in parts[2:]:
        part = part.strip()
        if not part:
            continue
        field, sep, value = part.partition("=")
        field = field.strip().lower()
        if not sep or not field:
            raise ValueError("invalid record")
        if field in seen_fields:
            # First occurrence wins; the later value is discarded.
            warnings.append("duplicate:" + field)
            continue
        seen_fields.add(field)
        if field not in RECORD_PARAMS:
            warnings.append("unknown:" + field)
            continue
        if field == "v":
            values_text = value.strip()
        else:  # field == "exp"
            expires_text = value.strip()

    if values_text is None or expires_text is None:
        raise ValueError("invalid record")
    if not (expires_text.isascii() and expires_text.isdigit()):
        raise ValueError("invalid record")
    return {
        "id": ident,
        "model": model,
        "values": _parse_values(values_text),
        "expires_at": int(expires_text),
        "warnings": sorted(set(warnings)),
    }


def _check_grid(grid):
    if isinstance(grid, bool) or not isinstance(grid, int):
        raise ValueError("invalid grid")
    if not GRID_MIN <= grid <= GRID_MAX:
        raise ValueError("invalid grid")
    return grid


def grid_cell(values, grid):
    """Quantise one vector onto ``grid`` as ``floor(v/grid + 0.5)``."""
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError("invalid vector")
    if not MIN_DIM <= len(values) <= MAX_DIM:
        raise ValueError("invalid vector")
    _check_grid(grid)
    cell = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("invalid vector")
        if not math.isfinite(value):
            raise ValueError("invalid vector")
        cell.append(math.floor(value / grid + 0.5))
    return tuple(cell)


def _check_time(now):
    if not isinstance(now, int) or isinstance(now, bool):
        raise ValueError("invalid time")


def _cell_tuple(value):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or not value:
        raise ValueError("invalid cell")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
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
        if not isinstance(entry.get("expires_at"), int) or isinstance(entry.get("expires_at"), bool):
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
    if isinstance(expires, bool) or not isinstance(expires, int) or expires < 0:
        raise ValueError("invalid record")
    return {"id": ident, "model": model, "values": tuple(values), "expires_at": expires}


def _live(entry, now):
    # Half-open interval: the entry survives while ``now`` is strictly before
    # its expiry instant.
    return now < entry["expires_at"]


def _copy(state):
    """Build an independent working copy of a state mapping."""
    return {
        "entries": {key: dict(entry) for key, entry in state["entries"].items()},
        "leases": dict(state["leases"]),
        "committed": {key: tuple(cell) for key, cell in state["committed"].items()},
    }


def _is_self_key(key, skip):
    if key == skip:
        return True
    if isinstance(key, str) and isinstance(skip, str):
        return key.strip().lower() == skip.strip().lower()
    return False


def peers(state, record, now):
    """Count the visible, live neighbours of ``record`` in its own model cell.

    Only entries of the same folded model family, the same quantised cell,
    marked visible and not yet expired are counted; the record itself (matched
    by its entry key, case-insensitively folded) is never counted.
    """
    _check_state(state)
    _check_time(now)
    if not isinstance(record, dict):
        raise ValueError("invalid record")
    model = record.get("model")
    if not isinstance(model, str):
        raise ValueError("invalid record")
    probe_family = _family_key(model)
    cell = _cell_tuple(record.get("cell"))
    skip = record.get("id", "")
    total = 0
    for key, entry in state["entries"].items():
        if _is_self_key(key, skip):
            continue
        if not entry.get("visible", False):
            continue
        if _family_key(entry["model"]) != probe_family:
            continue
        if tuple(entry["cell"]) != cell:
            continue
        if not _live(entry, now):
            continue
        total += 1
    return total


def _gate_reasons(rec, cell, state, now, *, prior_ids=(), lease_counts=None):
    """Evaluate every gate for one folded record.

    Returns the sorted, de-duplicated tuple of all blocking reasons (empty
    when the record may be released).  Neighbour counts always read the frozen
    ``state`` snapshot; ``lease_counts`` carries the in-batch accumulated lease
    counters and ``prior_ids`` the ids already seen earlier in the batch.
    """
    reasons = []
    if not _live(rec, now):
        reasons.append("record-expired")
    if rec["id"] in state["committed"] or rec["id"] in prior_ids:
        reasons.append("duplicate")
    probe = {"id": rec["id"], "model": rec["model"], "cell": cell}
    if peers(state, probe, now) < PEERS_REQUIRED:
        reasons.append("k-anonymity")
    leases = state["leases"] if lease_counts is None else lease_counts
    if leases.get(rec["model"], 0) >= MODEL_LEASE:
        reasons.append("lease-exhausted")
    return tuple(sorted(set(reasons)))


def screen(state, record, now, grid=1):
    """Return the full verdict for one record; every reason is reported."""
    _check_state(state)
    _check_time(now)
    rec = _check_record(record)
    _check_grid(grid)
    cell = grid_cell(rec["values"], grid)
    reasons = _gate_reasons(rec, cell, state, now)
    return {"ok": not reasons, "cell": cell, "reasons": reasons}


def _coerce_batch_item(item):
    if isinstance(item, str):
        return parse_record(item)
    if isinstance(item, dict):
        return _check_record(item)
    raise ValueError("invalid record")


def release(state, raws, now, grid=1):
    """Run the ordered gate over one batch and commit it atomically.

    Every item is parsed/validated up front, before the caller's state is
    touched.  Neighbour counts use the pre-batch snapshot only, lease counters
    advance in input order, and every id seen earlier in the batch marks later
    occurrences as duplicate.  The batch lands entirely or not at all; the
    returned state is always a fresh mapping and the caller's state is never
    mutated.
    """
    _check_state(state)
    _check_time(now)
    if not isinstance(raws, (list, tuple)):
        raise ValueError("invalid batch")
    # Stage 1: parse and validate everything first.  Any failure raises before
    # a working copy is made, so the caller's mapping is untouched.
    records = [_coerce_batch_item(item) for item in raws]
    _check_grid(grid)

    # Working copy: all planning reads the frozen pre-batch contents; batch
    # rows are never inserted into this mapping during evaluation.
    work = _copy(state)
    lease_run = dict(work["leases"])
    prior_ids = set()
    reports = []
    accepted = []

    for rec in records:
        cell = grid_cell(rec["values"], grid)
        reasons = _gate_reasons(
            rec,
            cell,
            work,
            now,
            prior_ids=prior_ids,
            lease_counts=lease_run,
        )
        # Register the id only after its own verdict, so a record never
        # duplicates itself while every later occurrence is caught.
        prior_ids.add(rec["id"])
        outcome = "release" if not reasons else "hold"
        reports.append(
            {
                "id": rec["id"],
                "model": rec["model"],
                "cell": cell,
                "outcome": outcome,
                "reasons": reasons,
            }
        )
        if not reasons:
            accepted.append((rec, cell))
            # Leases accumulate in batch order for subsequent records.
            lease_run[rec["model"]] = lease_run.get(rec["model"], 0) + 1

    reports.sort(key=lambda row: (row["id"], row["model"]))
    report_rows = tuple(reports)
    released_ids = tuple(sorted(rec["id"] for rec, _ in accepted))

    if records and len(accepted) == len(records):
        # Whole batch is clean: land every record in the fresh state at once.
        for rec, cell in accepted:
            work["entries"][rec["id"]] = {
                "model": rec["model"],
                "cell": cell,
                "expires_at": rec["expires_at"],
                "visible": True,
            }
            work["committed"][rec["id"]] = cell
        work["leases"] = lease_run
        return {
            "state": work,
            "released": released_ids,
            "reports": report_rows,
            "codes": [],
        }

    # At least one record was held: the whole batch is withheld and not a
    # single row is written; ``work`` is an untouched copy of the input.
    return {
        "state": work,
        "released": (),
        "reports": report_rows,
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
    """Count entries, committed ledger ids, leases and distinct occupied cells."""
    _check_state(state)
    cells = {(entry["model"], tuple(entry["cell"])) for entry in state["entries"].values()}
    return {
        "entries": len(state["entries"]),
        "committed": len(state["committed"]),
        "leases": {key: state["leases"][key] for key in sorted(state["leases"])},
        "cells": len(cells),
    }
