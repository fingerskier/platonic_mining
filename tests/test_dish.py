import json

import numpy as np
import pytest

from petri import Dish
from petri.manager import Manager, list_presets, load_preset
from petri import render


def same(a: Dish, b: Dish) -> bool:
    if a.tick != b.tick or list(a.bodies) != list(b.bodies):
        return False
    if any(not np.array_equal(a.fields[n], b.fields[n]) for n in a.fields):
        return False
    for i, body in a.bodies.items():
        other = b.bodies[i]
        if body.energy != other.energy:
            return False
        if any(not np.array_equal(body.state[k], other.state[k]) for k in body.state):
            return False
    return a.rng.bit_generator.state == b.rng.bit_generator.state


def life_step(grid):
    n = sum(np.roll(np.roll(grid, dy, 0), dx, 1)
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
    return ((n == 3) | ((grid == 1) & (n == 2))).astype(np.int64)


def assemble(dish):
    grid = np.zeros((dish.H, dish.W), dtype=np.int64)
    for b in dish.bodies.values():
        grid[b.y:b.y + b.h, b.x:b.x + b.w] = b.state["cells"]
    return grid


def test_tiled_life_bodies_equal_one_big_life():
    dish = Dish(load_preset("life"), seed=3)
    grid = assemble(dish)
    assert grid[7:9].sum() > 0  # live cells on a boundary between bodies
    for _ in range(40):
        dish.step()
        grid = life_step(grid)
        assert np.array_equal(assemble(dish), grid)
    assert len(dish.bodies) == 36


@pytest.mark.parametrize("preset", sorted(list_presets()))
def test_presets_run_and_are_deterministic(preset):
    a, b = Dish(load_preset(preset), seed=7), Dish(load_preset(preset), seed=7)
    a.step(60)
    b.step(60)
    assert same(a, b)
    assert all(np.isfinite(f).all() and f.min() >= 0 for f in a.fields.values())
    c = Dish(load_preset(preset), seed=8)
    c.step(60)
    assert not same(a, c)


def intervene(dish):
    dish.step(5)
    dish.perturb("resource", 2, 2, 6, 6, 4.0)
    dish.spawn("mlp", {"size": [2, 2]}, 0, 0)
    with pytest.raises(ValueError):
        dish.spawn("mlp", {}, 0, 0)  # overlaps; still consumes randomness
    for bad in ({"rule": "B9/S23"}, {"table": [[0, 5]]}, {"size": "big"}, {"init": [[1, 2], [3]]}):
        with pytest.raises(ValueError):
            dish.spawn("ca", bad, 20, 20)
    dish.step(7)
    dish.kill(next(iter(dish.bodies)))
    dish.perturb("signal", 30, 30, 4, 4, 0.5, "add")
    dish.step(20)


def test_replay_reproduces_a_run_with_interventions():
    dish = Dish(load_preset("nets"), seed=1)
    intervene(dish)
    log = json.loads(json.dumps(dish.log()))
    again = Dish.replay(log["config"], log["seed"], log["events"], log["tick"])
    assert same(dish, again)
    control = Dish.replay(log["config"], log["seed"], [], log["tick"])
    assert not same(dish, control)


def test_save_load_and_fork_continue_identically(tmp_path):
    config = load_preset("thing0")
    config["spawn"][0]["grid"] = {"rows": 5, "cols": 5, "origin": [8, 8]}  # leave room to spawn
    dish = Dish(config, seed=2)
    intervene(dish)
    dish.save(tmp_path / "d.npz")
    loaded, forked = Dish.load(tmp_path / "d.npz"), dish.fork()
    assert same(dish, loaded) and same(dish, forked)
    for d in (dish, loaded, forked):
        d.step(25)
    assert same(dish, loaded) and same(dish, forked)
    assert loaded.events == dish.events
    forked.perturb("resource", 0, 0, 48, 48, 0.0)
    forked.step(5)
    dish.step(5)
    assert not same(dish, forked)


def test_bodies_starve_without_food_and_cannot_mint_energy():
    config = {"size": [16, 16], "fields": {"resource": {"init": 0.0}, "signal": {"decay": 1.0}},
              "spawn": [{"kind": "mlp", "genome": {"emit_field": "resource"}, "count": 3}]}
    dish = Dish(config, seed=0)
    dish.step(200)
    assert not dish.bodies and dish.deaths == 3
    assert dish.fields["resource"].sum() == 0
    assert (dish.occ == -1).all()
    assert [e["cause"] for e in dish.events if e["type"] == "death"] == ["starved"] * 3


def test_uptake_moves_energy_from_field_to_body():
    config = {"size": [8, 8], "physics": {"base_cost": 0.0, "activity_cost": 0.0, "max_energy": 1e9},
              "fields": {"resource": {"init": 1.0}, "signal": {"decay": 1.0}},
              "spawn": [{"kind": "ca", "genome": {"size": [4, 4], "rule": "B/S012345678",
                                                  "init": [[1] * 4] * 4}, "x": 2, "y": 2}]}
    dish = Dish(config, seed=0)
    before = dish.fields["resource"].sum() + sum(b.energy for b in dish.bodies.values())
    dish.step(30)
    after = dish.fields["resource"].sum() + sum(b.energy for b in dish.bodies.values())
    assert after == pytest.approx(before)
    assert dish.bodies[1].energy > 5.0


def test_bad_input_is_rejected():
    dish = Dish({"size": [16, 16]})
    for bad in [lambda: dish.spawn("nope"), lambda: dish.spawn("ca", {"size": [40, 40]}),
                lambda: dish.spawn("ca", {"rule": "23/3"}), lambda: dish.perturb("nope", 0, 0),
                lambda: dish.perturb("signal", 0, 0, mode="mul"), lambda: dish.kill(99),
                lambda: Dish({"fields": {"resource": {"diffusion": 0.9}}}),
                lambda: Dish({"physics": {"gravity": 1}}),
                lambda: Dish({"physics": {"max_uptake": 1.5}}),
                lambda: Dish({"physics": {"base_cost": -1}}),
                lambda: dish.perturb("signal", 0, 0, value=float("nan")),
                lambda: dish.spawn("mlp", {"weights": {"w_in": 3}})]:
        with pytest.raises(ValueError):
            bad()


def test_wrapping_footprint_and_views():
    dish = Dish({"size": [16, 16]})
    dish.spawn("ca", {"size": [4, 4]}, 14, 14)
    dish.step(3)
    assert dish.view("bodies").sum() == 16
    assert dish.view("bodies")[0, 0] == 1 and dish.view("bodies")[15, 15] == 1
    text = render.ascii_view(render.region(dish.view("bodies"), 12, 12, 8, 8))
    assert len(text.splitlines()) == 9
    wide, factor = render.downsample(np.ones((48, 200)), 64)
    assert factor == 4 and wide.shape == (12, 50)
    data = render.image([dish.view("signal"), dish.view("resource"), None], [1.0, 5.0, None])
    assert data.startswith(b"\x89PNG")


def test_manager_runs_forks_and_snapshots(tmp_path):
    m = Manager(tmp_path)
    d = m.create(preset="thing0", seed=4)
    assert m.run(d, 30)["tick"] == 30
    twin = m.fork(d)
    m.autorun(d, 2000, until_tick=130)
    m.get(d).thread.join(timeout=30)
    assert m.status(d)["tick"] == 130 and not m.status(d)["running"]
    m.run(twin, 100)
    assert same(m.get(d).dish, m.get(twin).dish)
    m.snapshot(d, "s1")
    assert m.snapshots() == ["s1"]
    back = m.restore("s1")
    assert same(m.get(d).dish, m.get(back).dish)
    with pytest.raises(ValueError):
        m.snapshot(d, "../escape")
    with pytest.raises(ValueError):
        m.create(preset="thing0", dish_id=d)
    m.delete(d)
    assert d not in m.entries


def test_autorun_keeps_the_requested_rate(tmp_path):
    import time
    m = Manager(tmp_path)
    d = m.create(config={"size": [8, 8]})
    m.autorun(d, 30)
    time.sleep(2.0)
    tick = m.pause(d)["tick"]
    assert 50 <= tick <= 64
