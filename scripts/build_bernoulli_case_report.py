#!/usr/bin/env python3
"""Render the Qwen-4B-setting Bernoulli case analysis into one report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--confidence-summary", type=Path, required=True)
    parser.add_argument("--fixed-bins", type=Path, required=True)
    return parser.parse_args()


def value(item: Any, digits: int = 2) -> str:
    return "n/a" if item is None else f"{float(item):.{digits}f}"


def percent(item: Any, digits: int = 2) -> str:
    return "n/a" if item is None else f"{100.0 * float(item):.{digits}f}%"


def main() -> None:
    args = parse_args()
    candidate = json.loads((args.result_dir / "candidate_summary.json").read_text())
    selected = json.loads((args.result_dir / "mechanism/selected_case_metrics.json").read_text())["summaries"]
    population = json.loads((args.result_dir / "population/population_summary.json").read_text())["aggregate"]
    with args.confidence_summary.open(newline="") as handle:
        decode = {row["model_key"]: row for row in csv.DictReader(handle)}
    with args.fixed_bins.open(newline="") as handle:
        fixed_rows = list(csv.DictReader(handle))
    fixed_high = next(
        row for row in fixed_rows if row["mask"] == "all_non_eos" and row["probability_bin"] == "0.9-1.0"
    )

    p02 = selected["bernoulli_correct_p02"]
    p07 = selected["bernoulli_correct_p07"]
    vpop = population["vanilla_wrong_bernoulli_correct"]
    bpop = population["base_wrong_bernoulli_correct"]
    lines = [
        "# Bernoulli OPD case analysis — Qwen3-1.7B → Qwen3-4B",
        "",
        "## Scope and selection",
        "",
        "This analysis reuses the saved AIME24 K=4 rollouts of Base, Vanilla OPD step 119, and Bernoulli OPD step 39. Cases are paired by problem and sample slot; no response was regenerated. Token probabilities are counterfactually rescored on the exact same saved prefixes by Base, Qwen3-4B teacher, Vanilla, and Bernoulli.",
        "",
        f"- Vanilla-wrong/Bernoulli-correct paired samples: **{candidate['paired_case_counts']['vanilla_wrong_bernoulli_correct']}**.",
        f"- Base-wrong/Bernoulli-correct paired samples: **{candidate['paired_case_counts']['base_wrong_bernoulli_correct']}**.",
        f"- Strong problems where all four Vanilla samples are wrong and Bernoulli has at least one correct sample: **{candidate['strong_problem_counts']['vanilla_all_wrong_bernoulli_any_correct']}**.",
        f"- Strong problems where all four Base samples are wrong and Bernoulli has at least one correct sample: **{candidate['strong_problem_counts']['base_all_wrong_bernoulli_any_correct']}**.",
        "",
        "## Case 1: Vanilla is wrong, Bernoulli is correct",
        "",
        "**Problem.** Find the least positive `m` such that `m^4+1` is divisible by `p^2`, where `p` is the least prime admitting such a solution. Ground truth: **110**.",
        "",
        "Vanilla correctly identifies `p=17`, but follows the residue `a0=2`, lifts it to `155`, and then incorrectly treats that lift as the globally smallest positive solution. The missing step is to compare the lifts of all four roots of `x^4=-1 (mod 17)`.",
        "",
        "Bernoulli continues that search: it also considers the residue class `8 (mod 17)`, whose Hensel lift is `110 (mod 289)`, verifies the congruence, and correctly selects 110 rather than 155. This is a useful example because both models know the relevant number theory; the difference is premature commitment versus completing the comparison across candidate roots.",
        "",
        "| Item | Vanilla wrong trajectory | Bernoulli correct trajectory |",
        "|---|---:|---:|",
        "| Response tokens | 6,118 | 12,080 |",
        f"| Mean chosen-token probability under Vanilla/Bernoulli | — | {value(p02['vanilla_mean_chosen_probability'],4)} / {value(p02['bernoulli_mean_chosen_probability'],4)} |",
        f"| Mean EOS probability under Vanilla/Bernoulli on the correct prefix | — | {value(p02['vanilla_mean_eos_probability'],6)} / {value(p02['bernoulli_mean_eos_probability'],6)} |",
        f"| Prefixes where Bernoulli EOS probability is lower than Vanilla | — | {percent(p02['bernoulli_eos_lower_than_vanilla_fraction'])} |",
        "",
        "## Case 2: Base is wrong, Bernoulli is correct",
        "",
        "**Problem.** Aya walks 9 km and spends `t` minutes at a coffee shop. Two total-time observations determine `s` and `t`; find the total time at speed `s+1/2`. Ground truth: **204 minutes**.",
        "",
        "Base makes the decisive error immediately: it writes `9/s=4`, silently dropping the coffee-shop time from a total-time equation. That gives `s=2.25`; later algebra repeatedly encounters contradictions, but the model retains the initial commitment and ends at 196.",
        "",
        "Bernoulli keeps the nuisance variable in both equations, `9/s=4-t/60` and `9/(s+2)=2.4-t/60`, obtains `s=2.5` and `t=24`, and then computes `180+24=204`. Its correct response is 3,020 tokens versus Base's 2,603 tokens: only 417 tokens longer, so the gain here is not explained by extreme verbosity but by preserving and solving the missing variable.",
        "",
        "| Item | Base wrong trajectory | Bernoulli correct trajectory |",
        "|---|---:|---:|",
        "| Response tokens | 2,603 | 3,020 |",
        f"| Mean chosen-token probability under Vanilla/Bernoulli | — | {value(p07['vanilla_mean_chosen_probability'],4)} / {value(p07['bernoulli_mean_chosen_probability'],4)} |",
        f"| Mean EOS probability under Vanilla/Bernoulli on the correct prefix | — | {value(p07['vanilla_mean_eos_probability'],6)} / {value(p07['bernoulli_mean_eos_probability'],6)} |",
        f"| Prefixes where Bernoulli EOS probability is lower than Vanilla | — | {percent(p07['bernoulli_eos_lower_than_vanilla_fraction'])} |",
        "",
        "## Population-level checks over all paired successes",
        "",
        "| Paired success set | Pairs | Mean length delta | High-conf teacher-suppression tokens | Vanilla direction agreement | Bernoulli direction agreement | Vanilla mean suppression | Bernoulli mean suppression |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Vanilla wrong → Bernoulli correct | {vpop['num_pairs']} | {value(vpop['mean_length_delta_tokens'],1)} | {vpop['base_high_conf_teacher_suppression_tokens']} | {percent(vpop['vanilla_direction_agreement'])} | {percent(vpop['bernoulli_direction_agreement'])} | {value(vpop['vanilla_mean_suppression'],5)} | {value(vpop['bernoulli_mean_suppression'],5)} |",
        f"| Base wrong → Bernoulli correct | {bpop['num_pairs']} | {value(bpop['mean_length_delta_tokens'],1)} | {bpop['base_high_conf_teacher_suppression_tokens']} | {percent(bpop['vanilla_direction_agreement'])} | {percent(bpop['bernoulli_direction_agreement'])} | {value(bpop['vanilla_mean_suppression'],5)} | {value(bpop['bernoulli_mean_suppression'],5)} |",
        "",
        "## Connection to the loss design",
        "",
        f"Across ordinary AIME24 generations, the share of sampled tokens with confidence at least 0.9 falls from **{float(decode['base']['pS_ge_0.9_percent']):.2f}%** for Base and **{float(decode['vanilla']['pS_ge_0.9_percent']):.2f}%** for Vanilla to **{float(decode['bernoulli']['pS_ge_0.9_percent']):.2f}%** for Bernoulli. Mean response length rises from {float(decode['base']['mean_response_length']):.0f} (Base) and {float(decode['vanilla']['mean_response_length']):.0f} (Vanilla) to {float(decode['bernoulli']['mean_response_length']):.0f} tokens (Bernoulli), while sample accuracy rises to {float(decode['bernoulli']['accuracy_percent']):.2f}% versus {float(decode['vanilla']['accuracy_percent']):.2f}% and {float(decode['base']['accuracy_percent']):.2f}%.",
        "",
        f"On identical fixed Base rollouts, **{float(fixed_high['token_share_percent']):.2f}%** of non-EOS tokens lie in the `p_base in [0.9,1.0]` bin. Yet this bin receives only **{float(fixed_high['vanilla_gradient_mass_percent']):.2f}%** of the Vanilla theoretical gradient-proxy mass, compared with **{float(fixed_high['bernoulli_gradient_mass_percent']):.2f}%** for Bernoulli. This is the cleanest connection to the objective: Vanilla multiplies the log-ratio correction by `(1-p_S)`, whereas Bernoulli uses `p_S-p_T`, so confident commitments are no longer nearly gradient-invisible.",
        "",
        "## Interpretation guardrails",
        "",
        "- A high-confidence token is not automatically an erroneous token. Most are syntax, common reasoning glue, or correct deterministic continuations.",
        "- Teacher disagreement supplies a correction direction, not a proof that the teacher is correct at every token.",
        "- Longer reasoning is not by itself the mechanism. The paired successes include both longer and shorter Bernoulli responses; the stronger claim is that Bernoulli reduces premature local commitment and reallocates probability toward alternative continuations.",
        "- The same-prefix probability and EOS comparisons are mechanistic evidence, but the case selection is post hoc. They should be presented as qualitative support, not as an unbiased estimate of causal effect size.",
        "- Aggregate fixed-rollout results do not show uniformly better teacher alignment for every high-confidence token. The defensible conclusion is selective correction, not global teacher imitation.",
        "",
        "## Artifacts",
        "",
        "- `candidate_pairs.csv` / `candidate_pairs.json`: all paired textual cases.",
        "- `population/population_case_metrics.csv`: per-case same-prefix statistics.",
        "- `population/population_ranked_token_events.csv`: ranked token events across all paired successes.",
        "- `mechanism/selected_token_metrics.csv`: every token for the four selected wrong/correct trajectories.",
        "- `mechanism/ranked_token_events.csv`: high-confidence suppression, correct-token preference, and EOS-suppression events.",
    ]
    (args.result_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
