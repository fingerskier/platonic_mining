# petri

A virtual petri dish: a substrate plus a population of automata, which runs on
its own and which a model can watch and poke over MCP.

## Run it

```sh
uv sync
uv run petri presets                      # list the built-in dishes
uv run petri run thing0 --steps 500       # run one and print metrics + a picture
uv run petri run nets --every 100 --view resource
uv run pytest
```

`uv run petri-mcp` starts the MCP server on stdio. `.mcp.json` at the repo
root registers it with Claude Code as `petri`.

## Model

- **Substrate**: a toroidal grid of named scalar fields. Each field has an
  initial value, diffusion, decay, inflow and a cap.
- **Bodies**: automata occupying a rectangular footprint. Footprints may not
  overlap. A body has a kind, a genome (its structure and rules, as JSON),
  internal state and an energy store.
- **Kinds**: the type of automaton. A kind sees only the patch of substrate
  under and just around its body, and returns what it emits, how much food it
  asks for and how active it was. Built in:
  - `ca`: a grid cellular automaton with an outer-totalistic lookup table.
    Bodies couple through their edge cells via the `signal` field.
  - `mlp`: a small recurrent neural net.
- **Physics** belongs to the dish, not the kind, so different kinds compete on
  the same terms: bodies take up the energy field, pay a base cost plus a cost
  per unit of activity, and die at zero energy.

One tick: every body senses the same pre-tick fields; the substrate diffuses,
decays and refills; then uptake, emissions and costs are applied.

## Presets

| Preset | What it is |
|---|---|
| `thing0` | 6 x 6 grid of 8 x 8 cellular automata, each with its own random rule |
| `life` | The same grid, all B3/S23 and free to run: exactly one 48 x 48 Game of Life |
| `nets` | Twenty random recurrent nets on a patchy resource field |

A config is JSON with `size`, `fields`, `physics` and `spawn`; see the files
in `presets/` and the `dish_create` tool description.

## Reproducibility

A run is a function of config, seed and the logged external events (`spawn`,
`perturb`, `kill`). `Dish.replay` rebuilds a dish from those. To see what an
intervention did, `fork` first and compare with the untouched fork at the same
tick.

## MCP tools

| Purpose | Tools |
|---|---|
| Discover | `catalog` |
| Lifecycle | `dish_create`, `dish_delete`, `fork`, `snapshot`, `restore` |
| Time | `run`, `autorun`, `pause` |
| Monitor | `metrics`, `history`, `events`, `observe`, `image`, `bodies`, `body_inspect` |
| Input | `spawn`, `perturb`, `kill` |
| Audit | `replay_log` |

Snapshots are written under `$PETRI_HOME` (default `./.petri`).

## Adding a kind

Write a class with `name`, `halo`, `doc`, `resolve`, `compile`, `create`,
`step` and `describe`, decorate it with `@register`, and import its module.
The contract is documented in `kinds/__init__.py`; `kinds/ca.py` is the
shortest example.

## Not here yet

Reproduction and mutation inside the dish, search over genomes, measures of
interestingness, GPU acceleration.
