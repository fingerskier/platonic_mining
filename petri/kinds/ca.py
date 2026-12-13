"""Cellular automaton bodies: a small grid with an outer-totalistic rule."""

from __future__ import annotations

import re

import numpy as np

from . import Action, register


def life_table(rule: str) -> list[list[int]]:
    """Parse a two-state rule such as ``B3/S23`` into a lookup table."""
    m = re.fullmatch(r"B([0-8]*)/S([0-8]*)", rule.strip(), flags=re.I)
    if not m:
        raise ValueError(f"rule must look like 'B3/S23', got {rule!r}")
    table = [[0] * 9, [0] * 9]
    for n in m.group(1):
        table[0][int(n)] = 1
    for n in m.group(2):
        table[1][int(n)] = 1
    return table


@register
class CA:
    name = "ca"
    halo = 1
    doc = (
        "Grid cellular automaton. Genome: size [h, w] (default [8, 8]); "
        "states k (default 2); rule: 'random', a 'B3/S23' string (k=2 only) "
        "or table, a k x (8*(k-1)+1) list giving the next state from "
        "[own state][sum of the 8 neighbours' states]; init: 'random' "
        "(with density, default 0.3) or an h x w list of states; io_field "
        "(default 'signal') and threshold (default 0.5). Cells just outside "
        "the body count as state 1 where io_field exceeds the threshold, and "
        "each non-zero cell adds 1 to io_field, so adjacent bodies see each "
        "other's edge cells. Non-zero cells feed and cost activity."
    )

    def resolve(self, genome: dict, rng: np.random.Generator) -> dict:
        g = dict(genome)
        h, w = (int(v) for v in g.get("size", [8, 8]))
        if h < 1 or w < 1:
            raise ValueError("size must be positive")
        k = int(g.get("states", 2))
        if k < 2:
            raise ValueError("states must be at least 2")
        sums = 8 * (k - 1) + 1

        table = g.pop("table", None)
        rule = g.pop("rule", "random" if table is None else None)
        if table is None:
            if rule == "random":
                table = rng.integers(0, k, size=(k, sums))
                table[0, 0] = 0  # empty space stays empty
                table = table.tolist()
            else:
                if k != 2:
                    raise ValueError("rule strings need states=2; give a table")
                table = life_table(rule)
        t = np.asarray(table)
        if t.shape != (k, sums) or t.min() < 0 or t.max() >= k:
            raise ValueError(f"table must be {k} x {sums} with entries below {k}")

        init = g.get("init", "random")
        if isinstance(init, str):
            if init != "random":
                raise ValueError("init must be 'random' or a grid of states")
            density = float(g.pop("density", 0.3))
            alive = rng.random((h, w)) < density
            init = (alive * rng.integers(1, k, size=(h, w))).tolist()
        cells = np.asarray(init)
        if cells.shape != (h, w) or cells.min() < 0 or cells.max() >= k:
            raise ValueError(f"init must be {h} x {w} with entries below {k}")

        return {
            "size": [h, w],
            "states": k,
            "table": t.tolist(),
            "init": cells.tolist(),
            "io_field": str(g.get("io_field", "signal")),
            "threshold": float(g.get("threshold", 0.5)),
        }

    def compile(self, genome: dict) -> dict:
        return {"table": np.asarray(genome["table"], dtype=np.int64)}

    def create(self, genome: dict, rng: np.random.Generator) -> dict:
        return {"cells": np.asarray(genome["init"], dtype=np.int64)}

    def step(self, genome, params, state, sense, energy, rng) -> Action:
        cells = state["cells"]
        h, w = cells.shape
        outside = sense.get(genome["io_field"])
        if outside is None:
            pad = np.zeros((h + 2, w + 2), dtype=np.int64)
        else:
            pad = (outside > genome["threshold"]).astype(np.int64)
        pad[1:-1, 1:-1] = cells
        total = sum(
            pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if (dy, dx) != (0, 0)
        )
        new = params["table"][cells, total]
        live = (new > 0).astype(float)
        return Action(
            state={"cells": new},
            emit={genome["io_field"]: live},
            uptake=live,
            activity=float(live.sum()),
        )

    def announce(self, genome: dict, state: dict) -> dict:
        return {genome["io_field"]: (state["cells"] > 0).astype(float)}

    def describe(self, genome: dict, state: dict) -> dict:
        cells = state["cells"]
        return {
            "live_cells": int((cells > 0).sum()),
            "cells": ["".join(".123456789"[min(int(v), 9)] for v in row) for row in cells],
        }
