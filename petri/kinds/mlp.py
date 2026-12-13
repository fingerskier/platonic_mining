"""Neural bodies: a small recurrent net reading and writing the substrate."""

from __future__ import annotations

import numpy as np

from . import Action, register

WEIGHTS = ("w_in", "w_h", "w_out", "b_out")


@register
class MLP:
    name = "mlp"
    halo = 1
    doc = (
        "Small recurrent neural net. Genome: size [h, w] (default [3, 3]); "
        "hidden units (default 8); fields it senses (default ['resource', "
        "'signal']); emit_field (default 'signal'); weights: 'random' (with "
        "scale, default 0.5) or a dict of w_in, w_h, w_out, b_out. Inputs "
        "are the sensed patches including a one-cell border, its energy and "
        "a constant. Outputs per cell: an emission in [-1, 1] added to "
        "emit_field, and an uptake share in [0, 1]. Activity is total uptake "
        "plus total absolute emission."
    )

    def _shapes(self, g: dict) -> dict[str, tuple[int, ...]]:
        h, w = g["size"]
        n_in = len(g["fields"]) * (h + 2) * (w + 2) + 2
        n_hid = g["hidden"]
        n_out = 2 * h * w
        return {
            "w_in": (n_hid, n_in),
            "w_h": (n_hid, n_hid),
            "w_out": (n_out, n_hid),
            "b_out": (n_out,),
        }

    def resolve(self, genome: dict, rng: np.random.Generator) -> dict:
        h, w = (int(v) for v in genome.get("size", [3, 3]))
        hidden = int(genome.get("hidden", 8))
        if h < 1 or w < 1 or hidden < 1:
            raise ValueError("size and hidden must be positive")
        g = {
            "size": [h, w],
            "hidden": hidden,
            "fields": [str(f) for f in genome.get("fields", ["resource", "signal"])],
            "emit_field": str(genome.get("emit_field", "signal")),
        }
        shapes = self._shapes(g)
        weights = genome.get("weights", "random")
        if isinstance(weights, str):
            if weights != "random":
                raise ValueError("weights must be 'random' or a dict of arrays")
            scale = float(genome.get("scale", 0.5))
            weights = {k: rng.normal(0.0, scale, size=s).tolist() for k, s in shapes.items()}
        for k, s in shapes.items():
            if np.asarray(weights.get(k)).shape != s:
                raise ValueError(f"weights[{k!r}] must have shape {s}")
        g["weights"] = {k: np.asarray(weights[k], dtype=float).tolist() for k in WEIGHTS}
        return g

    def compile(self, genome: dict) -> dict:
        return {k: np.asarray(genome["weights"][k], dtype=float) for k in WEIGHTS}

    def create(self, genome: dict, rng: np.random.Generator) -> dict:
        return {"hidden": np.zeros(genome["hidden"])}

    def step(self, genome, params, state, sense, energy, rng) -> Action:
        h, w = genome["size"]
        n = (h + 2) * (w + 2)
        parts = [
            sense[f].ravel() if f in sense else np.zeros(n) for f in genome["fields"]
        ]
        x = np.concatenate(parts + [np.array([energy / 10.0, 1.0])])
        hidden = np.tanh(params["w_in"] @ x + params["w_h"] @ state["hidden"])
        out = params["w_out"] @ hidden + params["b_out"]
        emit = np.tanh(out[: h * w]).reshape(h, w)
        uptake = (1.0 / (1.0 + np.exp(-out[h * w :]))).reshape(h, w)
        return Action(
            state={"hidden": hidden},
            emit={genome["emit_field"]: emit},
            uptake=uptake,
            activity=float(uptake.sum() + np.abs(emit).sum()),
        )

    def describe(self, genome: dict, state: dict) -> dict:
        return {"hidden": [round(float(v), 3) for v in state["hidden"]]}
