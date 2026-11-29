"""Bounded cross-entropy search and paired rollout statistics."""
from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import mean, median
from typing import Iterable

import numpy as np

from policy.config import DEFAULT_PARAMS, ControllerParams


# Search bounds, not alternative defaults. Keep grasp geometry, joint limits and
# the fixture clearance margin fixed; a faster simulation is not a safety check.
BOUNDS = {
    "cart_speed_mps": (0.20, 0.32),
    "approach_height_m": (0.10, 0.15),
    "carry_height_m": (0.22, 0.27),
    "retreat_height_m": (0.08, 0.13),
    "grasp_wait_steps": (10, 16),
    "release_wait_steps": (14, 20),
    "release_clearance_m": (0.010, 0.025),
}


@dataclass(frozen=True)
class Scenario:
    task: str
    seed: int


def scenario_split(
    tasks: tuple[str, ...], train: range, held_out: range,
) -> tuple[tuple[Scenario, ...], tuple[Scenario, ...]]:
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("provide at least one task and no duplicates")
    if not train or not held_out or min(train[0], train[-1], held_out[0], held_out[-1]) < 0:
        raise ValueError("need nonempty, nonnegative train and held-out seed sets")
    if not set(train).isdisjoint(held_out):
        raise ValueError("training and held-out seeds must be disjoint")
    return tuple(Scenario(t, s) for t in tasks for s in train), tuple(
        Scenario(t, s) for t in tasks for s in held_out
    )


@dataclass(frozen=True)
class Outcome:
    success: bool
    quality: float | None
    steps: int


@dataclass(frozen=True)
class Metrics:
    episodes: int
    completed: int
    mean_q: float | None
    median_steps: float | None

    @property
    def rank(self) -> tuple[float, float, float]:
        return (
            self.completed / self.episodes,
            self.mean_q if self.mean_q is not None else -float("inf"),
            -self.median_steps if self.median_steps is not None else -float("inf"),
        )


def summarize(outcomes: Iterable[Outcome]) -> Metrics:
    rows = list(outcomes)
    if not rows:
        raise ValueError("cannot score an empty batch")
    successes = [row for row in rows if row.success]
    qs = [row.quality for row in successes if row.quality is not None]
    if len(qs) != len(successes) or any(not np.isfinite(q) or not 0 <= q <= 1 for q in qs):
        raise ValueError("every completed episode must have finite engine quality in [0, 1]")
    return Metrics(len(rows), len(successes), mean(qs) if qs else None,
                   median(row.steps for row in successes) if successes else None)


class CEM:
    def __init__(self, seed: int, population: int, elite: int) -> None:
        if not 2 <= elite < population:
            raise ValueError("require 2 <= elite < population")
        defaults = [getattr(DEFAULT_PARAMS, key) for key in BOUNDS]
        self.lower, self.upper = np.array(list(BOUNDS.values()), dtype=float).T
        self.span = self.upper - self.lower
        self.mean = (defaults - self.lower) / self.span
        if not np.all((0 <= self.mean) & (self.mean <= 1)):
            raise ValueError("controller defaults changed: review the tuning bounds")
        self.sigma = np.full_like(self.mean, 0.25)
        self.rng = np.random.default_rng(seed)
        self.population = population
        self.elite = elite

    def sample(self) -> np.ndarray:
        return np.clip(self.rng.normal(self.mean, self.sigma, (self.population, len(BOUNDS))), 0, 1)

    def decode(self, sample: np.ndarray) -> ControllerParams:
        values = self.lower + sample * self.span
        return replace(DEFAULT_PARAMS, **{
            key: int(round(value)) if isinstance(getattr(DEFAULT_PARAMS, key), int) else float(value)
            for key, value in zip(BOUNDS, values, strict=True)
        })

    def update(self, samples: np.ndarray, metrics: list[Metrics]) -> None:
        ranked = sorted(range(len(metrics)), key=lambda i: metrics[i].rank, reverse=True)
        winners = samples[ranked[:self.elite]]
        self.mean = winners.mean(axis=0)
        self.sigma = np.maximum(winners.std(axis=0), 0.05)
