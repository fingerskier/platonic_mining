"""The dish: a toroidal substrate of scalar fields and the bodies living on it.

One tick:
  1. every body senses the same pre-tick fields and chooses an Action
  2. the substrate moves on its own (diffusion, decay, inflow)
  3. the actions are applied: uptake, emissions, running costs, deaths

A run is a pure function of (config, seed, external events), so it can be
replayed exactly and compared with a fork that received no interventions.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .kinds import get_kind

FIELD_DEFAULTS = {"init": 0.0, "diffusion": 0.0, "decay": 0.0, "inflow": 0.0, "max": None}

DEFAULT_FIELDS = {
    "resource": {"init": 1.0, "diffusion": 0.1, "inflow": 0.01, "max": 5.0},
    "signal": {"decay": 1.0, "max": 1.0},
}

DEFAULT_PHYSICS = {
    "energy_field": "resource",  # the field bodies feed on
    "max_uptake": 0.2,  # largest share of a cell's energy field taken per tick
    "base_cost": 0.05,  # energy per tick for existing
    "activity_cost": 0.01,  # energy per unit of Action.activity
    "start_energy": 5.0,
    "max_energy": 50.0,
}

HISTORY_LIMIT = 2000


@dataclass
class Body:
    id: int
    kind: str
    genome: dict
    x: int
    y: int
    h: int
    w: int
    energy: float
    born: int
    state: dict
    params: dict
    activity: float = 0.0


class Dish:
    def __init__(self, config: dict | None = None, seed: int = 0):
        config = copy.deepcopy(config or {})
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0
        self.births = 0
        self.deaths = 0
        self.events: list[dict] = []
        self.history: list[dict] = []
        self.bodies: dict[int, Body] = {}
        self._next_id = 1

        self.H, self.W = (int(v) for v in config.get("size", [48, 48]))
        if self.H < 3 or self.W < 3:
            raise ValueError("size must be at least 3 x 3")
        self.sample_every = max(1, int(config.get("sample_every", 10)))
        self.physics = {**DEFAULT_PHYSICS, **config.get("physics", {})}
        unknown = set(self.physics) - set(DEFAULT_PHYSICS)
        if unknown:
            raise ValueError(f"unknown physics settings: {sorted(unknown)}")

        if not 0 <= self.physics["max_uptake"] <= 1:
            raise ValueError("max_uptake must be within 0..1")
        if min(self.physics["base_cost"], self.physics["activity_cost"]) < 0:
            raise ValueError("costs must not be negative")
        if not 0 < self.physics["start_energy"] <= self.physics["max_energy"]:
            raise ValueError("need 0 < start_energy <= max_energy")

        self.field_specs: dict[str, dict] = {}
        self.fields: dict[str, np.ndarray] = {}
        for name, spec in config.get("fields", DEFAULT_FIELDS).items():
            spec = {**FIELD_DEFAULTS, **spec}
            unknown = set(spec) - set(FIELD_DEFAULTS)
            if unknown:
                raise ValueError(f"field {name!r}: unknown settings {sorted(unknown)}")
            if not 0 <= spec["diffusion"] <= 0.25:
                raise ValueError(f"field {name!r}: diffusion must be within 0..0.25")
            if not 0 <= spec["decay"] <= 1:
                raise ValueError(f"field {name!r}: decay must be within 0..1")
            if spec["inflow"] < 0 or (spec["max"] is not None and spec["max"] <= 0):
                raise ValueError(f"field {name!r}: inflow must be >= 0 and max > 0")
            init = spec["init"]
            if isinstance(init, dict):
                lo, hi = init["random"]
                arr = self.rng.uniform(lo, hi, size=(self.H, self.W))
            else:
                arr = np.full((self.H, self.W), float(init))
            self.field_specs[name] = spec
            self.fields[name] = self._clip(name, arr)
        if self.physics["energy_field"] not in self.fields:
            raise ValueError(f"energy_field {self.physics['energy_field']!r} is not a field")

        self.occ = np.full((self.H, self.W), -1, dtype=np.int64)
        self.config = {
            "size": [self.H, self.W],
            "sample_every": self.sample_every,
            "physics": self.physics,
            "fields": self.field_specs,
            "spawn": config.get("spawn", []),
        }
        for entry in self.config["spawn"]:
            self._bootstrap(entry)
        self._sample()

    # ------------------------------------------------------------------ helpers

    def _clip(self, name: str, arr: np.ndarray) -> np.ndarray:
        return np.clip(arr, 0.0, self.field_specs[name]["max"])

    def _index(self, x: int, y: int, h: int, w: int, halo: int = 0):
        rows = (y - halo + np.arange(h + 2 * halo)) % self.H
        cols = (x - halo + np.arange(w + 2 * halo)) % self.W
        return np.ix_(rows, cols)

    def _log(self, type_: str, external: bool, **data) -> None:
        self.events.append({"tick": self.tick, "type": type_, "external": external, **data})

    def _emit(self, emit: dict, idx) -> None:
        """Add a body's emissions to the substrate under its footprint."""
        for name, delta in emit.items():
            if name == self.physics["energy_field"] or name not in self.fields:
                continue  # bodies cannot mint energy or invent fields
            arr = self.fields[name]
            arr[idx] = arr[idx] + np.nan_to_num(np.asarray(delta, dtype=float))
            self.fields[name] = self._clip(name, arr)

    def _field(self, name: str) -> np.ndarray:
        if name not in self.fields:
            raise ValueError(f"unknown field {name!r}; known: {sorted(self.fields)}")
        return self.fields[name]

    # ------------------------------------------------------------- interventions

    def spawn(self, kind: str, genome: dict | None = None, x: int = 0, y: int = 0,
              external: bool = True) -> int:
        """Instantiate an automaton with its top-left cell at (x, y)."""
        genome = genome or {}
        x, y = int(x), int(y)
        if external:
            self._log("spawn", True, kind=kind, genome=copy.deepcopy(genome), x=x, y=y)
        return self._place(kind, self._resolve(kind, genome), x, y)

    def _resolve(self, kind: str, genome: dict) -> dict:
        try:
            return get_kind(kind).resolve(genome, self.rng)
        except ValueError:
            raise
        except Exception as exc:  # malformed genomes must fail the same way on replay
            raise ValueError(f"invalid {kind} genome: {exc!r}") from exc

    def _place(self, kind: str, resolved: dict, x: int, y: int) -> int:
        k = get_kind(kind)
        h, w = resolved["size"]
        if h + 2 * k.halo > self.H or w + 2 * k.halo > self.W:
            raise ValueError(f"a {h} x {w} {kind} body does not fit in this dish")
        idx = self._index(x, y, h, w)
        if (self.occ[idx] >= 0).any():
            raise ValueError(f"footprint at ({x}, {y}) overlaps another body")
        body = Body(
            id=self._next_id, kind=kind, genome=resolved, x=x % self.W, y=y % self.H,
            h=h, w=w, energy=float(self.physics["start_energy"]), born=self.tick,
            state=k.create(resolved, self.rng), params=k.compile(resolved),
        )
        self._next_id += 1
        self.bodies[body.id] = body
        self.occ[idx] = body.id
        self.births += 1
        if hasattr(k, "announce"):
            self._emit(k.announce(resolved, body.state), idx)
        self._log("born", False, body=body.id, kind=kind, x=body.x, y=body.y, size=[h, w])
        return body.id

    def _bootstrap(self, entry: dict) -> None:
        kind, genome = entry["kind"], entry.get("genome", {})
        if "grid" in entry:
            grid = entry["grid"]
            ox, oy = grid.get("origin", [0, 0])
            gap = int(grid.get("gap", 0))
            for r in range(int(grid["rows"])):
                for c in range(int(grid["cols"])):
                    resolved = self._resolve(kind, genome)
                    h, w = resolved["size"]
                    self._place(kind, resolved, ox + c * (w + gap), oy + r * (h + gap))
        elif "count" in entry:
            for _ in range(int(entry["count"])):
                resolved = self._resolve(kind, genome)
                h, w = resolved["size"]
                for _ in range(200):
                    x = int(self.rng.integers(self.W))
                    y = int(self.rng.integers(self.H))
                    if not (self.occ[self._index(x, y, h, w)] >= 0).any():
                        self._place(kind, resolved, x, y)
                        break
                else:
                    self._log("spawn_failed", False, kind=kind, reason="no free space")
        else:
            self._place(kind, self._resolve(kind, genome), entry.get("x", 0), entry.get("y", 0))

    def perturb(self, field: str, x: int, y: int, w: int = 1, h: int = 1,
                value: float = 1.0, mode: str = "set") -> None:
        """Set or add a value over a rectangle of a substrate field."""
        if mode not in ("set", "add"):
            raise ValueError("mode must be 'set' or 'add'")
        arr = self._field(field)
        x, y, w, h = int(x), int(y), int(w), int(h)
        if not (1 <= w <= self.W and 1 <= h <= self.H):
            raise ValueError("rectangle must fit in the dish")
        if not np.isfinite(value):
            raise ValueError("value must be finite")
        self._log("perturb", True, field=field, x=x, y=y, w=w, h=h,
                  value=float(value), mode=mode)
        idx = self._index(x, y, h, w)
        arr[idx] = value if mode == "set" else arr[idx] + value
        self.fields[field] = self._clip(field, arr)

    def kill(self, body_id: int) -> None:
        self._log("kill", True, body=int(body_id))
        if int(body_id) not in self.bodies:
            raise ValueError(f"no living body {body_id}")
        self._remove(int(body_id), "killed")

    def _remove(self, body_id: int, cause: str) -> None:
        body = self.bodies.pop(body_id)
        self.occ[self._index(body.x, body.y, body.h, body.w)] = -1
        self.deaths += 1
        self._log("death", False, body=body_id, kind=body.kind, cause=cause,
                  age=self.tick - body.born)

    # ---------------------------------------------------------------- dynamics

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            self._step()

    def _step(self) -> None:
        ph = self.physics
        actions = []
        for body in self.bodies.values():  # insertion order is id order
            k = get_kind(body.kind)
            idx = self._index(body.x, body.y, body.h, body.w, k.halo)
            sense = {name: arr[idx] for name, arr in self.fields.items()}
            actions.append(
                (body, k.step(body.genome, body.params, body.state, sense, body.energy, self.rng))
            )

        for name, arr in self.fields.items():
            spec = self.field_specs[name]
            if spec["diffusion"]:
                lap = (np.roll(arr, 1, 0) + np.roll(arr, -1, 0)
                       + np.roll(arr, 1, 1) + np.roll(arr, -1, 1) - 4 * arr)
                arr = arr + spec["diffusion"] * lap
            arr = arr * (1.0 - spec["decay"]) + spec["inflow"]
            self.fields[name] = self._clip(name, arr)

        food = self.fields[ph["energy_field"]]
        dead = []
        for body, act in actions:
            idx = self._index(body.x, body.y, body.h, body.w)
            share = np.clip(np.nan_to_num(np.asarray(act.uptake, dtype=float)), 0.0, 1.0)
            taken = share * ph["max_uptake"] * food[idx]
            food[idx] -= taken
            self._emit(act.emit, idx)
            body.state = act.state
            body.activity = max(0.0, float(np.nan_to_num(act.activity)))
            body.energy = min(
                ph["max_energy"],
                body.energy + float(taken.sum()) - ph["base_cost"]
                - ph["activity_cost"] * body.activity,
            )
            if body.energy <= 0:
                dead.append(body.id)

        self.tick += 1
        for body_id in dead:
            self._remove(body_id, "starved")
        if self.tick % self.sample_every == 0:
            self._sample()

    # ------------------------------------------------------------- observation

    def metrics(self) -> dict:
        by_kind: dict[str, int] = {}
        for b in self.bodies.values():
            by_kind[b.kind] = by_kind.get(b.kind, 0) + 1
        fields = {}
        for name, arr in self.fields.items():
            hist, _ = np.histogram(arr, bins=16)
            p = hist[hist > 0] / arr.size
            fields[name] = {
                "total": round(float(arr.sum()), 4),
                "mean": round(float(arr.mean()), 4),
                "max": round(float(arr.max()), 4),
                "entropy_bits": round(float(-(p * np.log2(p)).sum()), 4),
            }
        bodies = list(self.bodies.values())
        return {
            "tick": self.tick,
            "bodies": len(bodies),
            "by_kind": by_kind,
            "births": self.births,
            "deaths": self.deaths,
            "body_energy": round(sum(b.energy for b in bodies), 4),
            "mean_activity": round(sum(b.activity for b in bodies) / len(bodies), 4) if bodies else 0.0,
            "oldest_age": max((self.tick - b.born for b in bodies), default=0),
            "fields": fields,
        }

    def _sample(self) -> None:
        m = self.metrics()
        self.history.append({
            "tick": m["tick"], "bodies": m["bodies"], "body_energy": m["body_energy"],
            "mean_activity": m["mean_activity"],
            **{f"{name}_total": f["total"] for name, f in m["fields"].items()},
        })
        del self.history[:-HISTORY_LIMIT]

    def body_summary(self, body: Body) -> dict:
        return {
            "id": body.id, "kind": body.kind, "x": body.x, "y": body.y,
            "size": [body.h, body.w], "energy": round(body.energy, 4),
            "age": self.tick - body.born, "activity": round(body.activity, 4),
        }

    def inspect(self, body_id: int) -> dict:
        if int(body_id) not in self.bodies:
            raise ValueError(f"no living body {body_id}")
        body = self.bodies[int(body_id)]
        return {
            **self.body_summary(body),
            "genome": body.genome,
            "state": get_kind(body.kind).describe(body.genome, body.state),
        }

    def view(self, name: str) -> np.ndarray:
        """A full-dish array: a field, 'bodies' (occupancy) or 'energy'."""
        if name in self.fields:
            return self.fields[name]
        if name == "bodies":
            return (self.occ >= 0).astype(float)
        if name == "energy":
            out = np.zeros((self.H, self.W))
            for b in self.bodies.values():
                out[self._index(b.x, b.y, b.h, b.w)] = b.energy
            return out
        raise ValueError(f"unknown view {name!r}; known: {self.views()}")

    def views(self) -> list[str]:
        return [*self.fields, "bodies", "energy"]

    # ------------------------------------------------------ replay, fork, save

    def fork(self) -> "Dish":
        return copy.deepcopy(self)

    def log(self) -> dict:
        """Everything needed to reproduce this run with ``Dish.replay``."""
        return {
            "config": self.config, "seed": self.seed, "tick": self.tick,
            "events": [e for e in self.events if e["external"]],
        }

    @classmethod
    def replay(cls, config: dict, seed: int, events: list[dict], until_tick: int) -> "Dish":
        dish = cls(config, seed)
        pending = [e for e in events if e.get("external")]
        i = 0
        while True:
            while i < len(pending) and pending[i]["tick"] == dish.tick:
                dish._apply(pending[i])
                i += 1
            if dish.tick >= until_tick:
                return dish
            dish._step()

    def _apply(self, event: dict) -> None:
        try:  # an intervention that failed originally fails the same way here
            if event["type"] == "spawn":
                self.spawn(event["kind"], event["genome"], event["x"], event["y"])
            elif event["type"] == "perturb":
                self.perturb(event["field"], event["x"], event["y"], event["w"],
                             event["h"], event["value"], event["mode"])
            elif event["type"] == "kill":
                self.kill(event["body"])
        except ValueError:
            pass

    def save(self, path: str | Path) -> None:
        arrays = {f"field:{name}": arr for name, arr in self.fields.items()}
        bodies = []
        for b in self.bodies.values():
            for key, arr in b.state.items():
                arrays[f"body:{b.id}:{key}"] = arr
            bodies.append({
                "id": b.id, "kind": b.kind, "genome": b.genome, "x": b.x, "y": b.y,
                "h": b.h, "w": b.w, "energy": b.energy, "born": b.born,
                "activity": b.activity, "state_keys": list(b.state),
            })
        meta = {
            "version": 1, "config": self.config, "seed": self.seed, "tick": self.tick,
            "births": self.births, "deaths": self.deaths, "next_id": self._next_id,
            "rng": self.rng.bit_generator.state, "events": self.events,
            "history": self.history, "bodies": bodies,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Dish":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            config = {**meta["config"], "spawn": []}
            dish = cls(config, meta["seed"])
            dish.config = meta["config"]
            dish.rng.bit_generator.state = meta["rng"]
            dish.tick, dish.births, dish.deaths = meta["tick"], meta["births"], meta["deaths"]
            dish._next_id = meta["next_id"]
            dish.events, dish.history = meta["events"], meta["history"]
            for name in dish.fields:
                dish.fields[name] = z[f"field:{name}"]
            for b in meta["bodies"]:
                body = Body(
                    id=b["id"], kind=b["kind"], genome=b["genome"], x=b["x"], y=b["y"],
                    h=b["h"], w=b["w"], energy=b["energy"], born=b["born"],
                    activity=b["activity"],
                    state={key: z[f"body:{b['id']}:{key}"] for key in b["state_keys"]},
                    params=get_kind(b["kind"]).compile(b["genome"]),
                )
                dish.bodies[body.id] = body
                dish.occ[dish._index(body.x, body.y, body.h, body.w)] = body.id
        return dish
