#!/usr/bin/env python3
"""Compare causal one-step Vanilla and Bernoulli OPD updates on one frozen batch."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vanilla-log", type=Path, required=True)
    parser.add_argument("--geometry-log", type=Path)
    parser.add_argument("--bernoulli-log", type=Path, required=True)
    parser.add_argument("--matched-geometry-log", type=Path)
    parser.add_argument("--matched-bernoulli-log", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--high-conf-threshold", type=float)
    parser.add_argument(
        "--filter-normalization",
        choices=["selected", "valid"],
        default="selected",
    )
    parser.add_argument("--print-geometry-scale", action="store_true")
    parser.add_argument("--print-bernoulli-scale", action="store_true")
    return parser.parse_args()


def dict_after(line: str, marker: str) -> dict[str, float] | None:
    index = line.find(marker)
    if index < 0:
        return None
    start = line.find("{", index + len(marker))
    if start < 0:
        return None
    value = ast.literal_eval(line[start:])
    return {str(key): float(item) for key, item in value.items() if isinstance(item, (int, float))}


def parse_log(path: Path) -> dict[str, Any]:
    train = None
    update = None
    coefficient = None
    for raw_line in path.read_text(errors="replace").splitlines():
        line = ANSI.sub("", raw_line)
        if "OPD coefficient:" in line:
            coefficient = float(line.rsplit(":", 1)[1].strip())
        if train is None and "step 0:" in line:
            train = dict_after(line, "step 0:")
        if update is None and "opd_update 0:" in line:
            update = dict_after(line, "opd_update 0:")
    if train is None or update is None:
        raise ValueError(f"{path}: missing step-0 train or OPD update metrics")
    return {"path": str(path), "coefficient": coefficient, "train": train, "update": update}


def match_scale(vanilla: dict[str, Any], bernoulli: dict[str, Any]) -> float:
    vanilla_norm = vanilla["train"]["train/grad_norm"]
    bernoulli_norm = bernoulli["train"]["train/grad_norm"]
    if not math.isfinite(vanilla_norm) or not math.isfinite(bernoulli_norm) or bernoulli_norm <= 0:
        raise ValueError(f"invalid gradient norms: vanilla={vanilla_norm}, bernoulli={bernoulli_norm}")
    return vanilla_norm / bernoulli_norm


def assert_same_frozen_batch(runs: list[dict[str, Any]]) -> dict[str, float]:
    keys = [
        "opd_update/all/student_prob_pre_mean",
        "opd_update/all/teacher_prob_mean",
        "opd_update/all/advantage_mean",
        "opd_update/all/advantage_abs_mean",
    ] + [f"opd_update/pS_bin_{index}/token_fraction" for index in range(10)]
    maximum_differences = {}
    for key in keys:
        values = [run["update"][key] for run in runs]
        difference = max(values) - min(values)
        maximum_differences[key] = difference
        if difference > 5e-6:
            raise ValueError(f"frozen-batch precondition failed for {key}: {values}")
    return maximum_differences


def gradient_mass_fractions(run: dict[str, Any]) -> list[float]:
    update = run["update"]
    masses = [
        update[f"opd_update/pS_bin_{index}/token_fraction"]
        * update[f"opd_update/pS_bin_{index}/applied_sampled_logit_grad_abs_mean"]
        for index in range(10)
    ]
    total = sum(masses)
    return [mass / total if total > 0 else 0.0 for mass in masses]


def compact(label: str, run: dict[str, Any]) -> dict[str, Any]:
    train = run["train"]
    update = run["update"]
    return {
        "label": label,
        "path": run["path"],
        "opd_coefficient": run["coefficient"],
        "gradient_norm": train["train/grad_norm"],
        "loss": train["train/loss"],
        "selected_fraction_percent": 100.0 * update["opd_update/selected_fraction"],
        "all_delta_logp_abs_mean": update["opd_update/all/delta_logp_abs_mean"],
        "all_delta_prob_abs_mean": update["opd_update/all/delta_prob_abs_mean"],
        "all_teacher_log_gap_reduction_mean": update["opd_update/all/teacher_log_gap_reduction_mean"],
        "all_teacher_prob_gap_reduction_mean": update["opd_update/all/teacher_prob_gap_reduction_mean"],
        "all_toward_teacher_percent": 100.0 * update["opd_update/all/toward_teacher_fraction"],
        "all_direction_agreement_percent": 100.0 * update["opd_update/all/direction_agreement_fraction"],
        "selected_delta_logp_abs_mean": update["opd_update/selected/delta_logp_abs_mean"],
        "selected_teacher_log_gap_reduction_mean": update[
            "opd_update/selected/teacher_log_gap_reduction_mean"
        ],
        "selected_teacher_prob_gap_reduction_mean": update[
            "opd_update/selected/teacher_prob_gap_reduction_mean"
        ],
        "selected_toward_teacher_percent": 100.0
        * update["opd_update/selected/toward_teacher_fraction"],
        "selected_direction_agreement_percent": 100.0
        * update["opd_update/selected/direction_agreement_fraction"],
        "high_p_delta_logp_abs_mean": update["opd_update/pS_bin_9/delta_logp_abs_mean"],
        "high_p_applied_gradient_proxy_mean": update[
            "opd_update/pS_bin_9/applied_sampled_logit_grad_abs_mean"
        ],
        "high_p_gradient_mass_percent": 100.0 * gradient_mass_fractions(run)[9],
        "high_p_teacher_log_gap_reduction_mean": update[
            "opd_update/pS_bin_9/teacher_log_gap_reduction_mean"
        ],
        "high_p_toward_teacher_percent": 100.0 * update["opd_update/pS_bin_9/toward_teacher_fraction"],
        "high_p_direction_agreement_percent": 100.0
        * update["opd_update/pS_bin_9/direction_agreement_fraction"],
    }


def plot(output_dir: Path, labeled_runs: list[tuple[str, dict[str, Any]]]) -> None:
    if plt is None:
        plot_with_gnuplot(output_dir, labeled_runs)
        return
    labels = [label for label, _ in labeled_runs]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        ("opd_update/pS_bin_{}/delta_logp_abs_mean", "Mean |delta log pS|"),
        ("opd_update/pS_bin_{}/teacher_log_gap_reduction_mean", "Teacher log-gap reduction"),
        ("opd_update/pS_bin_{}/toward_teacher_fraction", "Fraction moving toward teacher"),
        ("opd_update/pS_bin_{}/direction_agreement_fraction", "Update/teacher direction agreement"),
    ]
    x = list(range(10))
    for axis, (template, title) in zip(axes.flat, panels, strict=True):
        for label, run in labeled_runs:
            axis.plot(x, [run["update"][template.format(i)] for i in x], marker="o", label=label)
        axis.set_title(title)
        axis.set_xticks(x, [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in x], rotation=45)
        axis.set_xlabel("Pre-update sampled-token probability bin")
        axis.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "one_step_probability_bins.png", dpi=180)
    plt.close(fig)

    compact_rows = [compact(label, run) for label, run in labeled_runs]
    metrics = [
        "gradient_norm",
        "all_delta_logp_abs_mean",
        "all_teacher_log_gap_reduction_mean",
        "high_p_teacher_log_gap_reduction_mean",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for axis, key in zip(axes, metrics, strict=True):
        axis.bar(labels, [row[key] for row in compact_rows])
        axis.set_title(key.replace("_", " "))
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "one_step_summary.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    gradient_panels = [
        ("token_fraction", "Token fraction"),
        ("applied_sampled_logit_grad_abs_mean", "Mean applied gradient proxy"),
        ("gradient_mass_fraction", "Share of total gradient-proxy mass"),
    ]
    for label, run in labeled_runs:
        masses = gradient_mass_fractions(run)
        for axis, (key, _) in zip(axes, gradient_panels, strict=True):
            if key == "gradient_mass_fraction":
                values = masses
            else:
                values = [run["update"][f"opd_update/pS_bin_{i}/{key}"] for i in x]
            axis.plot(x, values, marker="o", label=label)
    for axis, (_, title) in zip(axes, gradient_panels, strict=True):
        axis.set_title(title)
        axis.set_xticks(x, [f"{i/10:.1f}-{(i+1)/10:.1f}" for i in x], rotation=45)
        axis.set_xlabel("Pre-update probability bin")
        axis.grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "one_step_gradient_redistribution.png", dpi=180)
    plt.close(fig)


def _gnuplot_quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace("'", "\\'")


def plot_with_gnuplot(output_dir: Path, labeled_runs: list[tuple[str, dict[str, Any]]]) -> None:
    """Generate the same figures without adding Python packages to the runtime."""
    if shutil.which("gnuplot") is None:
        return

    bin_metrics = [
        ("delta_logp", "opd_update/pS_bin_{}/delta_logp_abs_mean", "Mean |delta log pS|"),
        (
            "gap_reduction",
            "opd_update/pS_bin_{}/teacher_log_gap_reduction_mean",
            "Teacher log-gap reduction",
        ),
        ("toward_teacher", "opd_update/pS_bin_{}/toward_teacher_fraction", "Fraction moving toward teacher"),
        (
            "direction_agreement",
            "opd_update/pS_bin_{}/direction_agreement_fraction",
            "Update/teacher direction agreement",
        ),
    ]
    bin_files = []
    safe_labels = [label.replace("\t", " ") for label, _ in labeled_runs]
    for stem, template, _ in bin_metrics:
        path = output_dir / f"one_step_{stem}.tsv"
        lines = ["bin\t" + "\t".join(safe_labels)]
        for index in range(10):
            values = [run["update"][template.format(index)] for _, run in labeled_runs]
            lines.append(str(index) + "\t" + "\t".join(f"{value:.12g}" for value in values))
        path.write_text("\n".join(lines) + "\n")
        bin_files.append(path)

    xtics = ", ".join(f'"{i / 10:.1f}-{(i + 1) / 10:.1f}" {i}' for i in range(10))
    plots = []
    for (_, _, title), path in zip(bin_metrics, bin_files):
        plots.append(
            "set title '" + title + "'\n"
            "set xtics rotate by -45 (" + xtics + ")\n"
            "plot for [col=2:" + str(len(labeled_runs) + 1) + "] '"
            + _gnuplot_quote(path)
            + "' using 1:col with linespoints lw 2 pt 7 title columnheader(col)"
        )
    bins_script = output_dir / "one_step_probability_bins.gp"
    bins_script.write_text(
        "set terminal pngcairo size 2160,1440 enhanced font 'Arial,14'\n"
        f"set output '{_gnuplot_quote(output_dir / 'one_step_probability_bins.png')}'\n"
        "set datafile separator '\\t'\nset grid ytics\nset key outside top center horizontal\n"
        "set xlabel 'Pre-update sampled-token probability bin'\n"
        "set multiplot layout 2,2 rowsfirst\n"
        + "\n".join(plots)
        + "\nunset multiplot\n"
    )
    subprocess.run(["gnuplot", str(bins_script)], check=True)

    rows = [compact(label, run) for label, run in labeled_runs]
    summary_metrics = [
        ("gradient_norm", "Gradient norm"),
        ("all_delta_logp_abs_mean", "All-token mean |delta log pS|"),
        ("all_teacher_log_gap_reduction_mean", "All-token teacher log-gap reduction"),
        ("high_p_teacher_log_gap_reduction_mean", "High-p teacher log-gap reduction"),
    ]
    summary_files = []
    for key, _ in summary_metrics:
        path = output_dir / f"one_step_summary_{key}.tsv"
        path.write_text("label\tvalue\n" + "\n".join(f"{row['label']}\t{row[key]:.12g}" for row in rows) + "\n")
        summary_files.append(path)
    summary_plots = []
    for (_, title), path in zip(summary_metrics, summary_files):
        summary_plots.append(
            "set title '" + title + "'\nset xtics rotate by -20\n"
            "plot '" + _gnuplot_quote(path) + "' using 0:2:xticlabels(1) with boxes notitle"
        )
    summary_script = output_dir / "one_step_summary.gp"
    summary_script.write_text(
        "set terminal pngcairo size 2400,720 enhanced font 'Arial,13'\n"
        f"set output '{_gnuplot_quote(output_dir / 'one_step_summary.png')}'\n"
        "set datafile separator '\\t'\nset grid ytics\nset style fill solid 0.75 border -1\nset boxwidth 0.7\n"
        "set multiplot layout 1,4 rowsfirst\n"
        + "\n".join(summary_plots)
        + "\nunset multiplot\n"
    )
    subprocess.run(["gnuplot", str(summary_script)], check=True)

    gradient_specs = [
        ("token_fraction", "Token fraction"),
        ("applied_gradient", "Mean applied gradient proxy"),
        ("gradient_mass", "Share of total gradient-proxy mass"),
    ]
    gradient_files = []
    for stem, _ in gradient_specs:
        path = output_dir / f"one_step_{stem}.tsv"
        lines = ["bin\t" + "\t".join(safe_labels)]
        mass_by_run = [gradient_mass_fractions(run) for _, run in labeled_runs]
        for index in range(10):
            if stem == "token_fraction":
                values = [run["update"][f"opd_update/pS_bin_{index}/token_fraction"] for _, run in labeled_runs]
            elif stem == "applied_gradient":
                values = [
                    run["update"][f"opd_update/pS_bin_{index}/applied_sampled_logit_grad_abs_mean"]
                    for _, run in labeled_runs
                ]
            else:
                values = [masses[index] for masses in mass_by_run]
            lines.append(str(index) + "\t" + "\t".join(f"{value:.12g}" for value in values))
        path.write_text("\n".join(lines) + "\n")
        gradient_files.append(path)
    gradient_plots = []
    for (_, title), path in zip(gradient_specs, gradient_files):
        gradient_plots.append(
            "set title '" + title + "'\nset xtics rotate by -45 (" + xtics + ")\n"
            "plot for [col=2:" + str(len(labeled_runs) + 1) + "] '"
            + _gnuplot_quote(path)
            + "' using 1:col with linespoints lw 2 pt 7 title columnheader(col)"
        )
    gradient_script = output_dir / "one_step_gradient_redistribution.gp"
    gradient_script.write_text(
        "set terminal pngcairo size 2400,720 enhanced font 'Arial,13'\n"
        f"set output '{_gnuplot_quote(output_dir / 'one_step_gradient_redistribution.png')}'\n"
        "set datafile separator '\\t'\nset grid ytics\nset key outside top center horizontal\n"
        "set xlabel 'Pre-update sampled-token probability bin'\nset multiplot layout 1,3 rowsfirst\n"
        + "\n".join(gradient_plots)
        + "\nunset multiplot\n"
    )
    subprocess.run(["gnuplot", str(gradient_script)], check=True)

def main() -> None:
    args = parse_args()
    vanilla = parse_log(args.vanilla_log)
    geometry = parse_log(args.geometry_log) if args.geometry_log else None
    bernoulli = parse_log(args.bernoulli_log)
    bernoulli_scale = match_scale(vanilla, bernoulli)
    geometry_scale = match_scale(vanilla, geometry) if geometry else None
    vanilla["coefficient"] = 1.0 if vanilla["coefficient"] is None else vanilla["coefficient"]
    bernoulli["coefficient"] = 1.0 if bernoulli["coefficient"] is None else bernoulli["coefficient"]
    if args.print_geometry_scale:
        if geometry_scale is None:
            raise ValueError("--print-geometry-scale requires --geometry-log")
        print(f"{geometry_scale:.12g}")
        return
    if args.print_bernoulli_scale:
        print(f"{bernoulli_scale:.12g}")
        return

    labeled_runs = [("Vanilla", vanilla)]
    if geometry:
        geometry["coefficient"] = 1.0 if geometry["coefficient"] is None else geometry["coefficient"]
        labeled_runs.append(("GC-OPD", geometry))
    labeled_runs.append(("Bernoulli", bernoulli))
    if args.matched_geometry_log:
        if geometry_scale is None:
            raise ValueError("--matched-geometry-log requires --geometry-log")
        matched_geometry = parse_log(args.matched_geometry_log)
        matched_geometry["coefficient"] = (
            geometry_scale if matched_geometry["coefficient"] is None else matched_geometry["coefficient"]
        )
        labeled_runs.append(("GC-OPD (grad-norm matched)", matched_geometry))
    if args.matched_bernoulli_log:
        matched = parse_log(args.matched_bernoulli_log)
        matched["coefficient"] = (
            bernoulli_scale if matched["coefficient"] is None else matched["coefficient"]
        )
        labeled_runs.append(("Bernoulli (grad-norm matched)", matched))
    precondition = assert_same_frozen_batch([run for _, run in labeled_runs])
    payload = {
        "design": "same initial checkpoint, exact same saved rollout tokens and teacher scores, one optimizer step",
        "token_filter": (
            "all" if args.high_conf_threshold is None else f"student probability > {args.high_conf_threshold}"
        ),
        "filter_normalization": args.filter_normalization,
        "geometry_gradient_norm_match_scale": geometry_scale,
        "bernoulli_gradient_norm_match_scale": bernoulli_scale,
        "frozen_batch_maximum_metric_differences": precondition,
        "runs": [compact(label, run) for label, run in labeled_runs],
        "probability_bins": {
            label: [
                {
                    "bin": f"{i / 10:.1f}-{(i + 1) / 10:.1f}",
                    "token_fraction": run["update"][f"opd_update/pS_bin_{i}/token_fraction"],
                    "delta_logp_abs_mean": run["update"][f"opd_update/pS_bin_{i}/delta_logp_abs_mean"],
                    "applied_sampled_logit_grad_abs_mean": run["update"][
                        f"opd_update/pS_bin_{i}/applied_sampled_logit_grad_abs_mean"
                    ],
                    "gradient_mass_fraction": gradient_mass_fractions(run)[i],
                    "teacher_log_gap_reduction_mean": run["update"][
                        f"opd_update/pS_bin_{i}/teacher_log_gap_reduction_mean"
                    ],
                    "toward_teacher_fraction": run["update"][f"opd_update/pS_bin_{i}/toward_teacher_fraction"],
                    "direction_agreement_fraction": run["update"][
                        f"opd_update/pS_bin_{i}/direction_agreement_fraction"
                    ],
                }
                for i in range(10)
            ]
            for label, run in labeled_runs
        },
    }
    if args.output_dir is None:
        raise ValueError("--output-dir is required unless --print-bernoulli-scale is used")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    plot(args.output_dir, labeled_runs)
    print(json.dumps(payload["runs"], indent=2))


if __name__ == "__main__":
    main()
