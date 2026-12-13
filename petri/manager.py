"""Holds live dishes, runs them in the background and keeps snapshots on disk."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .dish import Dish

PRESETS = Path(__file__).parent / "presets"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
RUN_BUDGET_SECONDS = 20.0


def list_presets() -> dict[str, str]:
    return {p.stem: json.loads(p.read_text()).get("about", "") for p in sorted(PRESETS.glob("*.json"))}


def load_preset(name: str) -> dict:
    """A built-in preset by name, or a JSON config file by path."""
    path = PRESETS / f"{name}.json"
    if not path.is_file():
        path = Path(name)
    if not path.is_file():
        raise ValueError(f"no preset or file {name!r}; presets: {sorted(list_presets())}")
    return json.loads(path.read_text())


def _check(name: str) -> str:
    if not NAME.fullmatch(name):
        raise ValueError("names use letters, digits, '_', '.', '-' (64 at most)")
    return name


@dataclass
class Entry:
    dish: Dish
    lock: threading.RLock = field(default_factory=threading.RLock)
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    tps: float = 0.0
    until: int | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


class Manager:
    def __init__(self, home: str | Path | None = None):
        self.home = Path(home or os.environ.get("PETRI_HOME", ".petri"))
        self.entries: dict[str, Entry] = {}
        self._lock = threading.Lock()
        self._counter = 0

    # ------------------------------------------------------------------- dishes

    def _add(self, dish: Dish, dish_id: str | None) -> str:
        with self._lock:
            if dish_id is None:
                while True:
                    self._counter += 1
                    dish_id = f"dish{self._counter}"
                    if dish_id not in self.entries:
                        break
            elif _check(dish_id) in self.entries:
                raise ValueError(f"dish {dish_id!r} already exists")
            self.entries[dish_id] = Entry(dish)
            return dish_id

    def create(self, config: dict | None = None, preset: str | None = None,
               seed: int = 0, dish_id: str | None = None) -> str:
        if config is not None and preset is not None:
            raise ValueError("give a config or a preset, not both")
        if preset is not None:
            config = load_preset(preset)
        return self._add(Dish(config, seed), dish_id)

    def get(self, dish_id: str) -> Entry:
        try:
            return self.entries[dish_id]
        except KeyError:
            raise ValueError(f"no dish {dish_id!r}; dishes: {sorted(self.entries)}") from None

    def status(self, dish_id: str) -> dict:
        e = self.get(dish_id)
        with e.lock:
            return {
                "dish": dish_id, "tick": e.dish.tick, "bodies": len(e.dish.bodies),
                "size": [e.dish.H, e.dish.W], "running": e.running,
                "ticks_per_second": e.tps if e.running else 0,
            }

    def delete(self, dish_id: str) -> None:
        self.pause(dish_id)
        with self._lock:
            del self.entries[dish_id]

    # ------------------------------------------------------------------ running

    def run(self, dish_id: str, steps: int) -> dict:
        """Advance now, in the caller's thread, within a time budget."""
        e = self.get(dish_id)
        if e.running:
            raise ValueError("dish is on autorun; pause it before stepping by hand")
        if steps < 0:
            raise ValueError("steps must not be negative")
        done, start = 0, time.monotonic()
        with e.lock:
            while done < steps and time.monotonic() - start < RUN_BUDGET_SECONDS:
                e.dish._step()
                done += 1
        return {**self.status(dish_id), "stepped": done, "requested": steps}

    def autorun(self, dish_id: str, ticks_per_second: float, until_tick: int | None = None) -> dict:
        e = self.get(dish_id)
        if ticks_per_second <= 0:
            raise ValueError("ticks_per_second must be positive")
        self.pause(dish_id)
        e.tps, e.until = float(ticks_per_second), until_tick
        e.stop = threading.Event()
        e.thread = threading.Thread(target=self._loop, args=(e, e.stop), daemon=True)
        e.thread.start()
        return self.status(dish_id)

    @staticmethod
    def _loop(e: Entry, stop: threading.Event) -> None:
        origin, done = time.monotonic(), 0
        while not stop.is_set():
            began = time.monotonic()
            due = int((began - origin) * e.tps) - done
            with e.lock:
                while due > 0 and not stop.is_set():
                    if e.until is not None and e.dish.tick >= e.until:
                        stop.set()
                        break
                    e.dish._step()
                    done, due = done + 1, due - 1
                    if time.monotonic() - began > 0.05:
                        break  # let observers in
            if due > 0:  # cannot keep up: run flat out without owing a backlog
                origin, done = time.monotonic(), 0
            stop.wait(min(0.05, 1.0 / e.tps))

    def pause(self, dish_id: str) -> dict:
        e = self.get(dish_id)
        e.stop.set()
        if e.thread is not None and e.thread is not threading.current_thread():
            e.thread.join()
        e.thread = None
        return self.status(dish_id)

    # --------------------------------------------------------- forks, snapshots

    def fork(self, dish_id: str, new_id: str | None = None) -> str:
        e = self.get(dish_id)
        with e.lock:
            copy = e.dish.fork()
        return self._add(copy, new_id)

    def _snapshot_path(self, name: str) -> Path:
        return self.home / "snapshots" / f"{_check(name)}.npz"

    def snapshot(self, dish_id: str, name: str) -> str:
        e = self.get(dish_id)
        path = self._snapshot_path(name)
        with e.lock:
            e.dish.save(path)
        return str(path)

    def restore(self, name: str, dish_id: str | None = None) -> str:
        path = self._snapshot_path(name)
        if not path.is_file():
            raise ValueError(f"no snapshot {name!r}; snapshots: {self.snapshots()}")
        return self._add(Dish.load(path), dish_id)

    def snapshots(self) -> list[str]:
        return sorted(p.stem for p in (self.home / "snapshots").glob("*.npz"))
