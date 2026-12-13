"""A virtual petri dish: a substrate of fields plus a population of automata."""

from .dish import Dish
from .kinds import Action, get_kind, list_kinds, register

__all__ = ["Dish", "Action", "get_kind", "list_kinds", "register"]
