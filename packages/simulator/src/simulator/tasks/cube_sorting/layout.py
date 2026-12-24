"""What differs between two episodes of Cube Sorting: pure functions, so they can be tested without the simulator.

An episode is given by a combination (color of the cube, slot of the platform of that color), the order of the other two
platforms, and small offsets. Everything follows from the seed and the index of the episode.

Combinations are drawn in blocks: each block holds every allowed combination once, in random order. Any number of
complete blocks is therefore exactly balanced, e.g. 180 evaluation episodes = 20 blocks of the 9 combinations.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

COLORS = ("red", "green", "blue")
RGB = {"red": (0.80, 0.03, 0.03), "green": (0.03, 0.45, 0.06), "blue": (0.03, 0.10, 0.80)}
SLOTS = ("left", "middle", "right")  # as seen from the robot

Combination = tuple[int, int]  # (index in COLORS, index in SLOTS)
ALL_COMBINATIONS: tuple[Combination, ...] = tuple((c, s) for c in range(3) for s in range(3))
D1_COMBINATIONS: tuple[Combination, ...] = tuple((c, c) for c in range(3))
D2_COMBINATIONS: tuple[Combination, ...] = tuple((c, (c + k) % 3) for c in range(3) for k in range(2))
D2_MISSING: tuple[Combination, ...] = tuple(c for c in ALL_COMBINATIONS if c not in D2_COMBINATIONS)


def generator(seed: int, factor: str, index: int) -> random.Random:
    digest = hashlib.blake2b(f"{seed}:{factor}:{index}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "little"))


@dataclass(frozen=True)
class Layout:
    color: int  # of the cube
    slots: tuple[int, int, int]  # slots[color] = slot of the platform of that color
    cube_offset: tuple[float, float]
    platform_offsets: tuple[tuple[float, float], ...]  # by color

    @property
    def target_slot(self) -> int:
        return self.slots[self.color]


def draw_layout(seed: int, index: int, combinations, cube_range, platform_range: float) -> Layout:
    """Layout of episode ``index``; ``cube_range`` = (x, y) half-widths, ``platform_range`` = half-width in x and y, m."""
    block, place = divmod(index, len(combinations))
    order = list(combinations)
    generator(seed, "combination", block).shuffle(order)
    color, slot = order[place]

    rng = generator(seed, "layout", index)
    free = [s for s in range(3) if s != slot]
    rng.shuffle(free)
    slots = [slot if c == color else free.pop() for c in range(3)]
    cube = (rng.uniform(-cube_range[0], cube_range[0]), rng.uniform(-cube_range[1], cube_range[1]))
    platforms = tuple((rng.uniform(-platform_range, platform_range), rng.uniform(-platform_range, platform_range)) for _ in range(3))
    return Layout(color, tuple(slots), cube, platforms)
