from __future__ import annotations

import itertools
from typing import Literal

import numpy as np
from jaxtyping import Float

ActionName = Literal["forward", "left", "right"]

ACTIONS: dict[ActionName, dict] = {
    "forward": dict(forward=1, jump=1, camera=[0.0, 0.0]),
    "left": dict(forward=0, jump=1, camera=[0.0, -10.0]),
    "right": dict(forward=0, jump=1, camera=[0.0, 10.0]),
}

ACTION_IDS: dict[ActionName, int] = {
    "forward": 0,
    "left": 1,
    "right": 2,
}


def random_walk():
    while True:
        num_turns = np.random.choice([1, 2, 3, 4], p=[0.1, 0.3, 0.1, 0.5])
        num_forwards = np.random.randint(num_turns, 3 * num_turns)
        direction = np.random.choice(["left", "right"])
        bundle = ["forward"] * num_forwards + [direction] * num_turns
        np.random.shuffle(bundle)
        bundle = ["forward"] + bundle
        for action in bundle:
            for _ in range(9):
                yield action


# Blocks travelled per turtle unit (one forward action), measured on the released test episodes.
TURTLE_TO_BLOCKS = 0.171


def make_trajectory(length: int) -> list[ActionName]:
    return list(itertools.islice(random_walk(), length))


def simulate_turtle(
    actions: list[ActionName],
) -> Float[np.ndarray, "n 2"]:
    """Simulate turtle-style movement and return the (x, y) positions visited."""
    positions: list[tuple[float, float]] = []
    x, y = 0.0, 0.0
    heading_deg = 0.0  # 0 means pointing along +y
    positions.append((x, y))
    for action in actions:
        yaw = ACTIONS[action]["camera"][1]
        forward = ACTIONS[action]["forward"]
        heading_deg += yaw
        if forward:
            heading_rad = np.deg2rad(heading_deg)
            x += np.sin(heading_rad)
            y += np.cos(heading_rad)
        positions.append((x, y))
    return np.asarray(positions, dtype=np.float64)


def chamfer_distance(
    a: Float[np.ndarray, "n 2"],
    b: Float[np.ndarray, "m 2"],
) -> float:
    """Compute the bidirectional Chamfer distance between two 2D point sets."""
    diff = a[:, None, :] - b[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    a_to_b = np.sqrt(d2.min(axis=1)).mean()
    b_to_a = np.sqrt(d2.min(axis=0)).mean()
    return float(a_to_b + b_to_a)


def make_low_chamfer_trajectory(
    length: int = 1024,
    top_p: float = 0.1,
    cutoff: int = 256,
    num_samples: int = 100,
    window: int | None = None,
    min_drift: float | None = None,
    touch_every: int | None = None,
    touch_radius: float = 4.0,
) -> list[ActionName]:
    """Sample trajectories and return one with low self-overlap chamfer distance.

    The top ``top_p`` is taken among the candidates that pass the optional filters below;
    a filter that no candidate passes is ignored. ``touch_every`` rejects most random
    walks, so raise ``num_samples`` with it.

    Args:
        window: End of the scored tail ``[cutoff, window)``; None scores the whole tail.
            ``window=1024`` matches the released test set's selection at longer ``length``.
        min_drift: Keep candidates whose tail gets at least this many blocks from the
            context.
        touch_every: Keep candidates whose tail returns within ``touch_radius`` blocks of
            the context at least once every this many frames.
        touch_radius: Revisit radius in blocks.
    """
    trajectories: list[list[ActionName]] = [
        make_trajectory(length) for _ in range(num_samples)
    ]
    distances: list[float] = []
    tail_dists: list[np.ndarray] = []  # per tail frame, blocks to the nearest context point
    for traj in trajectories:
        positions = simulate_turtle(traj)
        before_cutoff = positions[:cutoff]
        after_cutoff = positions[cutoff:window]
        distances.append(chamfer_distance(before_cutoff, after_cutoff))
        diff = after_cutoff[:, None, :] - before_cutoff[None, :, :]
        tail_dists.append(np.sqrt(np.sum(diff * diff, axis=-1).min(axis=1)) * TURTLE_TO_BLOCKS)

    candidates = np.arange(num_samples)
    if min_drift is not None:
        far = candidates[[tail_dists[i].max() >= min_drift for i in candidates]]
        if len(far) > 0:
            candidates = far

    if touch_every is not None:
        touching = candidates[
            [
                all(d[a : a + touch_every].min() < touch_radius for a in range(0, len(d), touch_every))
                for d in (tail_dists[i] for i in candidates)
            ]
        ]
        if len(touching) > 0:
            candidates = touching

    order = candidates[np.argsort(np.asarray(distances)[candidates])]
    keep_count = max(1, int(np.ceil(top_p * len(candidates))))
    top_indices = order[:keep_count]
    chosen = int(np.random.choice(top_indices))
    return trajectories[chosen]
