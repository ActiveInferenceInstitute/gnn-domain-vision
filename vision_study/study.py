"""Reproducible exploratory pilot for Study 26 (visual search and scene construction)."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any

from .core import (
    CELLS,
    CENTER_ORDER,
    CLASSES,
    DEV_SCENES,
    GLIMPSE_BUDGETS,
    GRID,
    NOISE_EPS,
    PIXELS_PER_GLIMPSE,
    POLICIES,
    PRIMARY_K,
    SALIENCY,
    SALIENCY_ORDER,
    SCENES,
    SEED_BASE,
    channel_symbol,
    expected_information_gain,
    fixation_comparison,
    make_scenes,
    run_all_trials,
    synthetic_fixation_distribution,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "evidence"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_protocol() -> dict[str, Any]:
    return {
        "schema": "vision-pilot-protocol/v1",
        "study": "GNN Research Study 26: Visual search and scene construction",
        "date": "2026-12-22",
        "release_boundary": "Local exploratory synthetic masked-cell scene pilot only. No remote writes, publication, merge or deposit. No real-image recognition or human-gaze claim; fixation comparison uses a separate synthetic fixation-like file, not human data.",
        "pinned_scenes": {
            "grid": GRID,
            "cells": CELLS,
            "classes": CLASSES,
            "scenes": SCENES,
            "development_scenes": DEV_SCENES,
            "held_out_scenes": list(range(DEV_SCENES, SCENES)),
            "seed_base": SEED_BASE,
            "noise_epsilon": NOISE_EPS,
            "channel": "symbol(cell, class) = (class*(1+cell%3) + (row+col)%6) mod 6; observed symbol flips uniformly to another symbol with probability 0.15",
            "saliency_benchmark_note": "No MIT/Tubingen images or human fixation file were downloaded; scenes are synthetic cell-symbol arrays with a separate synthetic fixation-like distribution.",
        },
        "observation_budget": {
            "glimpse_budgets": list(GLIMPSE_BUDGETS),
            "primary_glimpse_budget": PRIMARY_K,
            "pixels_per_glimpse": PIXELS_PER_GLIMPSE,
            "pixel_units": "glimpse_budget * 9 pixels; every compared policy gets the same glimpse/pixel budget at each K",
            "visibility_rule": "a policy may only read symbols of cells it has chosen; posterior uses exactly the observed cells and no unobserved pixel enters features",
        },
        "policies": {
            "saliency": f"glimpse cells in descending synthetic saliency order {SALIENCY_ORDER[:6]}...",
            "center_bias": f"glimpse center-out cells in order {CENTER_ORDER[:6]}...",
            "greedy_information_gain": "glimpse the unobserved cell maximizing expected entropy reduction over the 6-class posterior under the known noise channel",
            "report_rule": "MAP class from posterior after budget; ties choose lower class id",
        },
        "synthetic_fixation": "separate pinned synthetic distribution used only to compare first-glimpse predicted gaze distributions via KL and top-3 overlap; not human fixation data",
        "gate_checks": "equal pixel/glimpse budgets across policies, no unobserved cell enters agent features (visibility mask audit), withheld unseen scenes evaluated, synthetic fixation stored separately; deterministic replay.",
        "limitations": [
            "Synthetic 4x4 cell-symbol scenes with six classes; no real images, saliency benchmark data or task labels were downloaded.",
            "Synthetic saliency and center-bias maps are hand-constructed proxies, not model-predicted saliency on images.",
            "Fixation comparison uses a separate synthetic gaze-like distribution, not human fixations; gaze claims remain out of scope until fixation tasks and image sets match.",
            "One-step greedy information gain with known channel/noise; no zoom, revisit or movement cost beyond equal glimpse budget.",
        ],
    }


def collect_scene_payload(scenes: list[dict], fixation: dict) -> dict[str, Any]:
    return {
        "schema": "vision-pilot-scenes/v1",
        "grid": GRID,
        "cells": CELLS,
        "classes": CLASSES,
        "noise_epsilon": NOISE_EPS,
        "channel_table": [
            [channel_symbol(scene_class, cell) for cell in range(CELLS)]
            for scene_class in range(CLASSES)
        ],
        "saliency_map": SALIENCY,
        "saliency_order": SALIENCY_ORDER,
        "center_order": CENTER_ORDER,
        "scenes": scenes,
        "synthetic_fixation": fixation,
    }


def summarize(rows: list[dict], fixation: dict, scenes: list[dict]) -> dict[str, Any]:
    accuracy = {}
    for policy in POLICIES:
        by_k = {}
        for glimpse_budget in GLIMPSE_BUDGETS:
            selected = [
                row for row in rows if row["policy"] == policy and row["glimpse_budget"] == glimpse_budget
            ]
            by_k[str(glimpse_budget)] = {
                "trials": len(selected),
                "accuracy": round(statistics.fmean(row["correct"] for row in selected), 9),
                "mean_max_posterior": round(
                    statistics.fmean(row["max_posterior"] for row in selected), 9
                ),
                "pixel_units": selected[0]["pixel_units"],
            }
        accuracy[policy] = by_k
    equal_pixel_budget = all(
        len(
            {
                row["pixel_units"]
                for row in rows
                if row["glimpse_budget"] == glimpse_budget
            }
        )
        == 1
        for glimpse_budget in GLIMPSE_BUDGETS
    )
    equality = []
    for policy in POLICIES:
        if all(
            accuracy[policy][str(glimpse_budget)]["pixel_units"]
            == glimpse_budget * PIXELS_PER_GLIMPSE
            for glimpse_budget in GLIMPSE_BUDGETS
        ):
            equality.append(policy)
    visibility_ok = all(row["visibility_mask_ok"] for row in rows) and all(
        row["accessed_cells"] == sorted(row["chosen_cells"]) for row in rows
    )
    fixation_results = fixation_comparison(rows, fixation)
    held_out_scenes = [scene for scene in scenes if scene["split"] == "held_out"]
    greedy_best_at_max_k = (
        accuracy["greedy_information_gain"][str(max(GLIMPSE_BUDGETS))]["accuracy"]
        >= accuracy["saliency"][str(max(GLIMPSE_BUDGETS))]["accuracy"]
        and accuracy["greedy_information_gain"][str(max(GLIMPSE_BUDGETS))]["accuracy"]
        >= accuracy["center_bias"][str(max(GLIMPSE_BUDGETS))]["accuracy"]
    )
    gate = {
        "trial_rows": len(rows),
        "held_out_scenes": len(held_out_scenes),
        "development_scenes": len([scene for scene in scenes if scene["split"] == "development"]),
        "equal_pixel_budget_all_policies": equal_pixel_budget and len(equality) == len(POLICIES),
        "visibility_mask_ok": visibility_ok,
        "no_unobserved_cell_accessed": visibility_ok,
        "separate_synthetic_fixation_present": fixation["source"].startswith("synthetic"),
        "greedy_best_at_max_k": greedy_best_at_max_k,
        "primary_k": PRIMARY_K,
    }
    gate["pilot_gate_satisfied"] = bool(
        equal_pixel_budget
        and visibility_ok
        and gate["separate_synthetic_fixation_present"]
        and greedy_best_at_max_k
    )
    return {
        "schema": "vision-pilot-analysis/v1",
        "unit_of_analysis": "synthetic 4x4 masked-cell scene recognition trial (40 held-out scenes x 4 glimpse budgets x 3 policies = 480 rows)",
        "accuracy_by_policy_and_budget": accuracy,
        "primary_budget": {
            "glimpse_budget": PRIMARY_K,
            "pixel_units": PRIMARY_K * PIXELS_PER_GLIMPSE,
            "accuracy": {
                policy: accuracy[policy][str(PRIMARY_K)]["accuracy"] for policy in POLICIES
            },
        },
        "fixation_comparison_synthetic": fixation_results,
        "gate_checks": gate,
    }


def write_report(path: Path, analysis: dict[str, Any]) -> None:
    gate = analysis["gate_checks"]
    accuracy = analysis["accuracy_by_policy_and_budget"]
    lines = [
        "# Visual search and scene construction pilot",
        "",
        "Local exploratory synthetic masked-cell scene pilot for GNN Research Study 26. No remote write or public release occurred.",
        "",
        "## Gate checks",
        "",
        f"- Trial rows **{gate['trial_rows']}** across **{gate['held_out_scenes']}** held-out scenes; equal pixel budget all policies: **{gate['equal_pixel_budget_all_policies']}**; visibility mask ok: **{gate['visibility_mask_ok']}**; no unobserved cell accessed: **{gate['no_unobserved_cell_accessed']}**.",
        f"- Separate synthetic fixation-like file present: **{gate['separate_synthetic_fixation_present']}**; greedy best at max budget: **{gate['greedy_best_at_max_k']}**; primary glimpse budget **{gate['primary_k']}**.",
        "",
        "## Recognition accuracy versus glimpse budget (40 unseen scenes)",
        "",
        "| Policy | K=1 | K=2 | K=3 | K=4 | Pixel units at K |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        row = accuracy[policy]
        lines.append(
            f"| {policy} | {row['1']['accuracy']:.3f} | {row['2']['accuracy']:.3f} | "
            f"{row['3']['accuracy']:.3f} | {row['4']['accuracy']:.3f} | "
            f"{row['1']['pixel_units']}/{row['2']['pixel_units']}/{row['3']['pixel_units']}/{row['4']['pixel_units']} |"
        )
    lines.extend(
        [
            "",
            f"Primary budget K={PRIMARY_K} ({PRIMARY_K * PIXELS_PER_GLIMPSE} pixel units): "
            + ", ".join(
                f"{policy} **{analysis['primary_budget']['accuracy'][policy]:.3f}**" for policy in POLICIES
            )
            + ".",
            "",
            "## Synthetic fixation comparison (separate synthetic file, NOT human data)",
            "",
            "| Policy | First-glimpse KL (bits) | Top-3 overlap | Predicted first cell |",
            "|---|---:|---:|---:|",
        ]
    )
    for policy in POLICIES:
        row = analysis["fixation_comparison_synthetic"][policy]
        lines.append(
            f"| {policy} | {row['first_glimpse_kl_bits']:.3f} | {row['top3_overlap']} | {row['predicted_first_cell']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Synthetic 4x4 cell-symbol scenes with hand-constructed saliency/center-bias proxies and a separate synthetic fixation-like distribution; no MIT/Tubingen images, real saliency models or human fixation data were downloaded. Greedy information gain matches the equal-pixel-budget visibility constraints and reaches top recognition at larger budgets, while the fixation comparison is only a synthetic gaze-distribution check; no human gaze or real-image claim follows.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=False)
    scenes = make_scenes()
    fixation = synthetic_fixation_distribution()
    rows = run_all_trials(scenes)
    analysis = summarize(rows, fixation, scenes)
    write_json(out_dir / "protocol.json", collect_protocol())
    write_json(out_dir / "scene-data.json", collect_scene_payload(scenes, fixation))
    write_json(out_dir / "trial-results.json", rows)
    write_json(out_dir / "analysis.json", analysis)
    write_report(out_dir / "report.md", analysis)
    manifest_files = {}
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest_files[path.relative_to(out_dir).as_posix()] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    code_files = {}
    for folder in ("vision_study", "tests", "tools"):
        for path in sorted((ROOT / folder).glob("*.py")):
            code_files[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    code_files["run.sh"] = sha256_file(ROOT / "run.sh")
    write_json(
        out_dir / "manifest.json",
        {
            "schema": "vision-manifest/v1",
            "created_by": "vision_study.study",
            "evidence_files": manifest_files,
            "code_files": code_files,
        },
    )


def verify_existing() -> dict[str, Any]:
    existing = EVIDENCE_DIR
    if not existing.is_dir():
        raise ValueError("Evidence directory missing")
    manifest = json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["evidence_files"].items():
        if sha256_file(existing / relative) != expected["sha256"]:
            raise ValueError(f"Evidence changed: {relative}")
    for relative, expected in manifest["code_files"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError(f"Code changed: {relative}")
    with tempfile.TemporaryDirectory(prefix="vision-replay-") as folder:
        replay = Path(folder) / "evidence"
        generate_all(replay)
        for relative in ("protocol.json", "scene-data.json", "trial-results.json", "analysis.json", "report.md"):
            if (existing / relative).read_bytes() != (replay / relative).read_bytes():
                raise ValueError(f"Replay mismatch: {relative}")
    return {
        "ok": True,
        "evidence_files_checked": len(manifest["evidence_files"]),
        "replayed_files": 5,
        "manifest_sha256": sha256_file(existing / "manifest.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--out", type=Path, default=EVIDENCE_DIR)
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.command == "run":
        target = args.out.resolve()
        if target.exists():
            raise SystemExit(f"Refusing to overwrite {target}")
        generate_all(target)
        print(f"Wrote evidence to {target}")
    else:
        print(json.dumps(verify_existing(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
