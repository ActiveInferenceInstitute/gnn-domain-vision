"""Synthetic masked-cell scenes, glance policies and visibility audit for Study 26."""

from __future__ import annotations

import math
import random
import statistics

SEED_BASE = 26000
GRID = 4
CELLS = GRID * GRID
CLASSES = 6
SCENES = 60
DEV_SCENES = 20
NOISE_EPS = 0.15
GLIMPSE_BUDGETS = (1, 2, 3, 4)
PRIMARY_K = 3
PIXELS_PER_GLIMPSE = 9
POLICIES = ("saliency", "center_bias", "greedy_information_gain")


def channel_symbol(scene_class: int, cell: int) -> int:
    multiplier = 1 + (cell % 3)
    shift = (cell // GRID + cell % GRID) % CLASSES
    return (scene_class * multiplier + shift) % CLASSES


def _saliency_map() -> list[float]:
    rng = random.Random(SEED_BASE + 77)
    raw = [round(rng.random(), 4) for _ in range(CELLS)]
    values = []
    for cell in range(CELLS):
        multiplier = 1 + (cell % 3)
        if multiplier == 1:
            values.append(round(raw[cell] * 0.4, 4))
        elif multiplier == 3:
            values.append(round(0.6 + 0.4 * raw[cell], 4))
        else:
            values.append(round(0.3 + 0.5 * raw[cell], 4))
    return values


SALIENCY = _saliency_map()


def center_rank(cell: int) -> float:
    row, col = cell // GRID, cell % GRID
    return abs(row - 1.5) + abs(col - 1.5)


SALIENCY_ORDER = sorted(range(CELLS), key=lambda cell: (-SALIENCY[cell], cell))
CENTER_ORDER = sorted(range(CELLS), key=lambda cell: (center_rank(cell), cell))


def make_scenes() -> list[dict]:
    rng = random.Random(SEED_BASE)
    scenes = []
    for scene_id in range(SCENES):
        scene_class = rng.randrange(CLASSES)
        symbols = []
        for cell in range(CELLS):
            base = channel_symbol(scene_class, cell)
            if rng.random() < NOISE_EPS:
                alternatives = [symbol for symbol in range(CLASSES) if symbol != base]
                symbols.append(rng.choice(alternatives))
            else:
                symbols.append(base)
        scenes.append(
            {
                "scene_id": scene_id,
                "split": "development" if scene_id < DEV_SCENES else "held_out",
                "class": scene_class,
                "symbols": symbols,
            }
        )
    return scenes


def synthetic_fixation_distribution() -> dict:
    """Separate synthetic gaze-like file (NOT real human fixations) for gaze comparison only."""
    rng = random.Random(SEED_BASE + 999)
    weights = []
    for cell in range(CELLS):
        value = rng.random() ** 3
        if center_rank(cell) <= 1:
            value += 0.8
        weights.append(value)
    total = sum(weights)
    distribution = [round(weight / total, 12) for weight in weights]
    # Normalize rounding drift onto the largest cell.
    drift = 1.0 - sum(distribution)
    top_cell = max(range(CELLS), key=lambda cell: distribution[cell])
    distribution[top_cell] = round(distribution[top_cell] + drift, 12)
    return {
        "source": "synthetic separate fixation-like distribution; not human data",
        "distribution": distribution,
        "top_cells": sorted(range(CELLS), key=lambda cell: (-distribution[cell], cell))[:3],
    }


def noise_likelihood(observed_symbol: int, scene_class: int, cell: int) -> float:
    base = channel_symbol(scene_class, cell)
    if observed_symbol == base:
        return 1.0 - NOISE_EPS
    return NOISE_EPS / (CLASSES - 1)


def posterior_from_observations(observations: dict[int, int]) -> list[float]:
    probabilities = []
    for scene_class in range(CLASSES):
        likelihood = 1.0
        for cell, symbol in observations.items():
            likelihood *= noise_likelihood(symbol, scene_class, cell)
        probabilities.append(likelihood)
    total = sum(probabilities)
    if total <= 0.0:
        return [1.0 / CLASSES] * CLASSES
    return [value / total for value in probabilities]


def entropy_bits(probabilities: list[float]) -> float:
    return -sum(p * math.log(p, 2.0) for p in probabilities if p > 1e-12)


def expected_information_gain(observations: dict[int, int], cell: int) -> float:
    posterior = posterior_from_observations(observations)
    prior_entropy = entropy_bits(posterior)
    expected_posterior_entropy = 0.0
    for symbol in range(CLASSES):
        symbol_probability = sum(
            posterior[scene_class] * noise_likelihood(symbol, scene_class, cell)
            for scene_class in range(CLASSES)
        )
        if symbol_probability <= 1e-12:
            continue
        next_observations = dict(observations)
        next_observations[cell] = symbol
        expected_posterior_entropy += symbol_probability * entropy_bits(
            posterior_from_observations(next_observations)
        )
    return prior_entropy - expected_posterior_entropy


def choose_next_cell(observations: dict[int, int], policy: str) -> int:
    if policy == "saliency":
        return next(cell for cell in SALIENCY_ORDER if cell not in observations)
    if policy == "center_bias":
        return next(cell for cell in CENTER_ORDER if cell not in observations)
    if policy == "greedy_information_gain":
        candidates = [cell for cell in range(CELLS) if cell not in observations]
        return max(
            candidates,
            key=lambda cell: (expected_information_gain(observations, cell), -cell),
        )
    raise ValueError(f"Unknown policy {policy}")


def run_policy(scene: dict, policy: str, glimpse_budget: int) -> dict:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy}")
    observations: dict[int, int] = {}
    chosen: list[int] = []
    accessed: set[int] = set()
    for _ in range(glimpse_budget):
        cell = choose_next_cell(observations, policy)
        chosen.append(cell)
        accessed.add(cell)
        observations[cell] = scene["symbols"][cell]
    posterior = posterior_from_observations(observations)
    predicted = max(range(CLASSES), key=lambda scene_class: (posterior[scene_class], -scene_class))
    visibility_mask_ok = (
        len(chosen) == glimpse_budget
        and len(set(chosen)) == glimpse_budget
        and accessed == set(chosen)
        and sorted(observations) == sorted(chosen)
    )
    return {
        "scene_id": scene["scene_id"],
        "split": scene["split"],
        "true_class": scene["class"],
        "policy": policy,
        "glimpse_budget": glimpse_budget,
        "chosen_cells": chosen,
        "accessed_cells": sorted(accessed),
        "observed_symbols": [observations[cell] for cell in chosen],
        "predicted_class": predicted,
        "correct": int(predicted == scene["class"]),
        "max_posterior": round(max(posterior), 9),
        "posterior": [round(value, 9) for value in posterior],
        "pixel_units": glimpse_budget * PIXELS_PER_GLIMPSE,
        "equals_glimpse_count_units": glimpse_budget,
        "visibility_mask_ok": visibility_mask_ok,
    }


def run_all_trials(scenes: list[dict]) -> list[dict]:
    rows = []
    for scene in scenes:
        if scene["split"] != "held_out":
            continue
        for glimpse_budget in GLIMPSE_BUDGETS:
            for policy in POLICIES:
                rows.append(run_policy(scene, policy, glimpse_budget))
    return rows


def first_glimpse_distribution(rows: list[dict], policy: str) -> list[float]:
    selected = [row for row in rows if row["policy"] == policy and row["glimpse_budget"] == 1]
    counts = [0] * CELLS
    for row in selected:
        counts[row["chosen_cells"][0]] += 1
    n = len(selected)
    return [(count + 0.5) / (n + 0.5 * CELLS) for count in counts]


def fixation_comparison(rows: list[dict], fixation: dict) -> dict:
    target = fixation["distribution"]
    result = {}
    target_top3 = set(fixation["top_cells"])
    for policy in POLICIES:
        distribution = first_glimpse_distribution(rows, policy)
        kl = sum(
            target[cell] * math.log(target[cell] / distribution[cell], 2.0)
            for cell in range(CELLS)
        )
        top3 = set(sorted(range(CELLS), key=lambda cell: (-distribution[cell], cell))[:3])
        result[policy] = {
            "first_glimpse_kl_bits": round(kl, 9),
            "top3_overlap": len(target_top3 & top3),
            "top3_cells": sorted(top3),
            "predicted_first_cell": max(range(CELLS), key=lambda cell: (distribution[cell], -cell)),
        }
    return result
