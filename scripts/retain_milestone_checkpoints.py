#!/usr/bin/env python3
"""Keep milestone and latest complete checkpoints during a long Slime run."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path


CHECKPOINT_RE = re.compile(r"iter_(\d{7})$")


def checkpoint_steps(save_dir: Path) -> dict[int, Path]:
    checkpoints: dict[int, Path] = {}
    for path in save_dir.glob("iter_*"):
        match = CHECKPOINT_RE.fullmatch(path.name)
        if path.is_dir() and match:
            checkpoints[int(match.group(1))] = path
    return checkpoints


def latest_complete_step(save_dir: Path) -> int | None:
    tracker = save_dir / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        return None
    value = tracker.read_text(encoding="utf-8").strip()
    if not value.isdigit():
        raise RuntimeError(f"invalid checkpoint tracker value {value!r}: {tracker}")
    return int(value)


def apply_retention(
    save_dir: Path,
    milestone_steps: frozenset[int],
    *,
    final_step: int,
    finalize: bool,
) -> dict[str, object]:
    checkpoints = checkpoint_steps(save_dir)
    latest = latest_complete_step(save_dir)
    if latest is None:
        return {"latest_step": None, "retained_steps": [], "removed_steps": []}
    if latest not in checkpoints:
        raise RuntimeError(
            f"tracker says iter_{latest:07d} is complete, but its directory is missing"
        )

    if finalize:
        if latest != final_step:
            raise RuntimeError(
                f"refusing final cleanup: latest step is {latest}, expected {final_step}"
            )
        retained = {final_step}
    else:
        # The latest complete save remains recoverable even when it is between
        # requested milestones. It is superseded safely by the next save.
        retained = {step for step in milestone_steps if step <= latest} | {latest}

    # Never touch a directory newer than the completion tracker: it may be a
    # checkpoint that is still being written.
    removed = sorted(
        step for step in checkpoints if step <= latest and step not in retained
    )
    for step in removed:
        shutil.rmtree(checkpoints[step])

    plan: dict[str, object] = {
        "finalized": finalize,
        "latest_step": latest,
        "milestone_steps": sorted(milestone_steps),
        "retained_steps": sorted(retained),
        "removed_steps": removed,
    }
    metadata = save_dir / "milestone_retention.json"
    temporary = metadata.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(metadata)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument("--milestone-step", type=int, action="append", required=True)
    parser.add_argument("--final-step", type=int, required=True)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=120)
    args = parser.parse_args()

    milestones = frozenset(args.milestone_step)
    if args.final_step not in milestones:
        raise ValueError("final step must also be a milestone step")
    if min(milestones) < 0 or args.poll_seconds < 1:
        raise ValueError("steps must be non-negative and poll-seconds must be positive")
    if args.finalize and args.watch:
        raise ValueError("--finalize and --watch are mutually exclusive")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    if args.watch:
        while True:
            plan = apply_retention(
                args.save_dir,
                milestones,
                final_step=args.final_step,
                finalize=False,
            )
            if plan["removed_steps"]:
                print(json.dumps(plan, sort_keys=True), flush=True)
            time.sleep(args.poll_seconds)
    else:
        print(
            json.dumps(
                apply_retention(
                    args.save_dir,
                    milestones,
                    final_step=args.final_step,
                    finalize=args.finalize,
                ),
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
