"""MCP server: lets a model watch and poke the dishes held by a Manager."""

from __future__ import annotations

import functools

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import render
from .kinds import list_kinds
from .manager import Manager, list_presets

mcp = MCPServer(
    "petri",
    instructions=(
        "A virtual petri dish: a toroidal grid of scalar fields (the "
        "substrate) with automata (bodies) living on it. Coordinates are "
        "x = column, y = row, from the top left, and wrap around. Start with "
        "catalog, then dish_create. A dish keeps running on its own after "
        "autorun; look in with metrics, history, events and observe. Every "
        "spawn, perturb and kill is logged, so to judge what an intervention "
        "did, fork the dish first and compare it with the untouched fork at "
        "the same tick."
    ),
)
manager = Manager()


def tool(fn):
    """Register a tool whose ValueErrors reach the model with their message."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    return mcp.tool()(wrapper)


@tool
def catalog() -> dict:
    """List automaton kinds (with their genome options), presets, live dishes and saved snapshots."""
    return {
        "kinds": list_kinds(),
        "presets": list_presets(),
        "dishes": [manager.status(d) for d in sorted(manager.entries)],
        "snapshots": manager.snapshots(),
    }


@tool
def dish_create(preset: str | None = None, config: dict | None = None, seed: int = 0,
                dish_id: str | None = None) -> dict:
    """Create a dish from a preset name or a config.

    A config has: size [rows, cols]; fields {name: {init: number or
    {"random": [lo, hi]}, diffusion: 0..0.25, decay: 0..1, inflow, max}};
    physics {energy_field, max_uptake, base_cost, activity_cost,
    start_energy, max_energy}; spawn: a list of {kind, genome} entries, each
    with x and y, or count (random free places), or grid {rows, cols, origin,
    gap}. Anything left out takes a default. The same config and seed always
    give the same run.
    """
    return manager.status(manager.create(config, preset, seed, dish_id))


@tool
def dish_delete(dish_id: str) -> str:
    """Stop and discard a live dish. Snapshots on disk are kept."""
    manager.delete(dish_id)
    return f"deleted {dish_id}"


@tool
def run(dish_id: str, steps: int) -> dict:
    """Advance a paused dish by a number of ticks and wait for it (stops early after about 20 s)."""
    return manager.run(dish_id, steps)


@tool
def autorun(dish_id: str, ticks_per_second: float = 20, until_tick: int | None = None) -> dict:
    """Let a dish run in the background, optionally stopping at a tick."""
    return manager.autorun(dish_id, ticks_per_second, until_tick)


@tool
def pause(dish_id: str) -> dict:
    """Stop a dish's background run."""
    return manager.pause(dish_id)


@tool
def metrics(dish_id: str) -> dict:
    """Current summary: tick, body counts, births, deaths, energy, and per-field total, mean, max and entropy."""
    e = manager.get(dish_id)
    with e.lock:
        return e.dish.metrics()


@tool
def history(dish_id: str, last: int = 50) -> list[dict]:
    """Time series sampled every few ticks: bodies, body energy, mean activity and field totals."""
    e = manager.get(dish_id)
    with e.lock:
        return e.dish.history[-max(1, last):]


@tool
def events(dish_id: str, since_tick: int = 0, external_only: bool = False,
           limit: int = 100) -> list[dict]:
    """The event log (born, death, and the external spawn, perturb, kill), newest last."""
    e = manager.get(dish_id)
    with e.lock:
        out = [ev for ev in e.dish.events
               if ev["tick"] >= since_tick and (ev["external"] or not external_only)]
    return out[-max(1, limit):]


@tool
def observe(dish_id: str, view: str = "signal", x: int = 0, y: int = 0,
            w: int | None = None, h: int | None = None, max_width: int = 64) -> str:
    """Text picture of a region. view is a field name, 'bodies' (where bodies are) or 'energy' (body energy)."""
    e = manager.get(dish_id)
    with e.lock:
        arr = render.region(e.dish.view(view), x, y, w, h)
        top = e.dish.field_specs.get(view, {}).get("max")
        tick = e.dish.tick
    return f"{dish_id} tick {tick} view {view}\n" + render.ascii_view(arr, top, max_width)


@tool
def image(dish_id: str, red: str | None = "signal", green: str | None = "resource",
          blue: str | None = "bodies", x: int = 0, y: int = 0,
          w: int | None = None, h: int | None = None) -> Image:
    """PNG of a region with one view per colour channel (a field name, 'bodies', 'energy' or null)."""
    e = manager.get(dish_id)
    with e.lock:
        names = [red, green, blue]
        if not any(names):
            raise ValueError("give at least one channel")
        chans = [render.region(e.dish.view(n), x, y, w, h) if n else None for n in names]
        tops = [e.dish.field_specs.get(n, {}).get("max") if n else None for n in names]
    return Image(data=render.image(chans, tops), format="png")


@tool
def bodies(dish_id: str, limit: int = 50, sort: str = "age") -> list[dict]:
    """Living bodies, with position, size, energy, age and activity. sort: age, energy, activity or id."""
    if sort not in ("age", "energy", "activity", "id"):
        raise ValueError("sort must be age, energy, activity or id")
    e = manager.get(dish_id)
    with e.lock:
        out = [e.dish.body_summary(b) for b in e.dish.bodies.values()]
    out.sort(key=lambda b: b[sort], reverse=sort != "id")
    return out[:max(1, limit)]


@tool
def body_inspect(dish_id: str, body_id: int) -> dict:
    """One body in full: its resolved genome (rule table or weights) and internal state."""
    e = manager.get(dish_id)
    with e.lock:
        return e.dish.inspect(body_id)


@tool
def spawn(dish_id: str, kind: str, x: int, y: int, genome: dict | None = None) -> dict:
    """Instantiate an automaton with its top-left cell at (x, y). See catalog for each kind's genome. Logged."""
    e = manager.get(dish_id)
    with e.lock:
        body_id = e.dish.spawn(kind, genome, x, y)
        return e.dish.body_summary(e.dish.bodies[body_id])


@tool
def perturb(dish_id: str, field: str, x: int, y: int, w: int = 1, h: int = 1,
            value: float = 1.0, mode: str = "set") -> str:
    """Set or add (mode) a value over a w x h rectangle of a field. Logged."""
    e = manager.get(dish_id)
    with e.lock:
        e.dish.perturb(field, x, y, w, h, value, mode)
        return f"{mode} {field} at tick {e.dish.tick}"


@tool
def kill(dish_id: str, body_id: int) -> str:
    """Remove a body. Logged."""
    e = manager.get(dish_id)
    with e.lock:
        e.dish.kill(body_id)
        return f"killed {body_id} at tick {e.dish.tick}"


@tool
def fork(dish_id: str, new_id: str | None = None) -> dict:
    """Copy a dish exactly, paused. Fork before intervening to keep an untouched control."""
    return manager.status(manager.fork(dish_id, new_id))


@tool
def snapshot(dish_id: str, name: str) -> str:
    """Save a dish to disk under a name."""
    return manager.snapshot(dish_id, name)


@tool
def restore(name: str, dish_id: str | None = None) -> dict:
    """Load a saved snapshot as a new paused dish."""
    return manager.status(manager.restore(name, dish_id))


@tool
def replay_log(dish_id: str) -> dict:
    """The config, seed and external events that reproduce this dish exactly."""
    e = manager.get(dish_id)
    with e.lock:
        return e.dish.log()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
