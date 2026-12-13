"""Run a dish without a model: ``petri run thing0 --steps 500``."""

from __future__ import annotations

import argparse
import json

from . import render
from .dish import Dish
from .manager import list_presets, load_preset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="petri", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="list built-in presets")
    sub.add_parser("mcp", help="start the MCP server on stdio")

    run = sub.add_parser("run", help="run a preset or a config file")
    run.add_argument("preset", help="preset name or path to a JSON config")
    run.add_argument("--steps", type=int, default=200)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--every", type=int, default=0, help="report every N ticks (0: only at the end)")
    run.add_argument("--view", default="signal", help="field, 'bodies' or 'energy'; 'none' for metrics only")
    run.add_argument("--save", help="write the final state to this .npz file")

    args = parser.parse_args(argv)
    if args.command == "presets":
        for name, about in list_presets().items():
            print(f"{name}: {about}")
        return
    if args.command == "mcp":
        from .server import main as serve
        serve()
        return

    dish = Dish(load_preset(args.preset), args.seed)

    def report() -> None:
        print(json.dumps(dish.metrics()))
        if args.view != "none":
            top = dish.field_specs.get(args.view, {}).get("max")
            print(render.ascii_view(dish.view(args.view), top))

    report()
    for i in range(1, args.steps + 1):
        dish.step()
        if (args.every and i % args.every == 0) or i == args.steps:
            report()
    if args.save:
        dish.save(args.save)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
