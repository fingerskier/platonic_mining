"""Automaton kinds.

A kind is the only thing the dish needs to know about a type of automaton.
To add one, write a class with the attributes and methods below and decorate
it with ``@register``:

    name: str        registry key, used in spawn specs
    halo: int        how many substrate cells beyond its footprint it senses
    doc: str         one-paragraph description of the genome, shown to models

    resolve(genome, rng) -> dict
        Turn a partial or symbolic genome ("random", a rule string) into a
        concrete JSON-able one. Must set ``size`` to ``[h, w]``. All
        randomness comes from ``rng`` so runs replay exactly.
    compile(genome) -> dict
        Arrays derived from a resolved genome, cached on the body.
    create(genome, rng) -> dict[str, ndarray]
        Initial internal state.
    step(genome, params, state, sense, energy, rng) -> Action
        ``sense`` maps each substrate field name to a patch of shape
        ``(h + 2*halo, w + 2*halo)`` centred on the footprint.
    describe(genome, state) -> dict
        Small JSON summary for inspection.
    announce(genome, state) -> dict            (optional)
        Emissions applied once when the body is placed, so neighbours can
        sense it on its first tick. Same form as ``Action.emit``.

Kinds never touch the dish, the energy accounting or other bodies: they see a
patch and return an Action, and the dish applies the same physics to all.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Action:
    """What a body does in one tick.

    state:    its next internal state
    emit:     field name -> (h, w) delta added to the substrate under it
    uptake:   (h, w) array or scalar in [0, 1], the share of the allowed
              uptake of the energy field it asks for at each cell
    activity: non-negative effort, charged by the dish as running cost
    """

    state: dict
    emit: dict = field(default_factory=dict)
    uptake: np.ndarray | float = 0.0
    activity: float = 0.0


_REGISTRY: dict[str, object] = {}


def register(cls):
    _REGISTRY[cls.name] = cls()
    return cls


def get_kind(name: str):
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown kind {name!r}; known: {sorted(_REGISTRY)}") from None


def list_kinds() -> dict[str, str]:
    return {name: kind.doc for name, kind in sorted(_REGISTRY.items())}


from . import ca, mlp  # noqa: E402,F401  (registers the built-in kinds)
