"""End-to-end Execution-Grounded Counterfactual Primal-Dual (ECP) experiment & report."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from tqdm.auto import tqdm

from agent_verify.analysis.darc_data import encode_or_load
from agent_verify.analysis.darc_fulltree_ecp_model import ECPPolicyCheckpoint
from agent_verify.analysis.darc_fulltree_ecp_training import strict_ecp_replay, train_ecp_policy
from agent_verify.analysis.darc_fulltree_experiment import (
    _load,
    _reference_budget,
    _rows_for_keys,
    _write_csv,
    _write_json,
)
from agent_verify.analysis.darc_fulltree_probes import ProbeBundle, extract_or_load_fulltree_probes
from agent_verify.analysis.darc_fulltree_value import DIRECT
from agent_verify.analysis.darc_fulltree_value_experiment import (
    Cohort,
    _add_cost,
    _baseline_rows,
    _csv,
    _read_cohort,
)
from agent_verify.analysis.darc_fulltree_value_report import _interval
from agent_verify.analysis.darc_model import select_device

RUN_SPECS: tuple[tuple[str, str, bool, bool], ...] = (
    ("ecp_full", "no_anchor", True, False),
    ("ecp_cp3_only", "no_anchor", True, True),
    ("ecp_no_probes", "no_anchor", False, False),
)

EVAL_POLICIES: tuple[tuple[str, str, str], ...] = (
    ("ECP-Alloc (Ours)", "ecp_full", "alloc"),
    ("ECP-PPO (Ours)", "ecp_full", "ppo"),
    ("ECP-Alloc · CP3-only", "ecp_cp3_only", "alloc"),
    ("ECP-Alloc · No-Probes", "ecp_no_probes", "alloc"),
)

PAPER_BASELINE_POLICIES: tuple[str, ...] = (
    "SeVRA-style Recoverability LR",
    "LatentGate-style Semantic Probe",
    "EvoRoute-style Experience TS",
    "VOI · budget-penalized",
    "VOI · cost-normalized",
)


def _yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _smoke(
    config: dict[str, Any],
    protocol: dict[str, Any],
    cohort: Cohort,
    encoded: Any,
    probes: ProbeBundle,
    output: Path,
    workflow_id: str,
) -> Path:
    tree = cohort.tree.subset(np.arange(4))
    folds = {key: 0 for key in tree.task_keys}
    default_variant = str(config.get("default_variant", "no_anchor"))
    with tempfile.TemporaryDirectory(prefix="darc-ecp-smoke-") as tmp_dir:
        tmp = Path(tmp_dir)
        for name, spec_variant, use_probes, cp3_only in RUN_SPECS:
            variant = default_variant if config.get("default_variant") else spec_variant
            ckpt_path = tmp / name / "model.pt"
            last_path = tmp / name / "last.pt"
            ckpt = train_ecp_policy(
                algorithm=name,
                settings=config["ecp"],
                experiment_id=workflow_id,
                all_states=cohort.states,
                encoded=encoded,
                probes=probes.features,
                train_tree=tree,
                params={**protocol["model"], **config["ecp"], "epochs": 1},
                optimization={**protocol["optimization"], "train_budget_fractions": [0.5]},
                anchor={**protocol["anchor"], "pretrain_epochs": 1},
                variant=variant,
                use_probes=use_probes,
                cp3_only=cp3_only,
                reference_budget=_reference_budget(tree),
                eval_fractions=[0.0, 0.5, 1.0],
                seed=cohort.seeds[0],
                fold=0,
                device_name="cpu",
                deterministic=True,
                checkpoint_path=ckpt_path,
                last_path=last_path,
                resume=False,
                progress={"tqdm": False},
            )
            loaded = ECPPolicyCheckpoint.load(ckpt_path)
            loaded.instantiate("cpu")
            for mode in ("ppo", "alloc"):
                rows = strict_ecp_replay(
                    policy_label=f"smoke-{name}-{mode}",
                    mode=mode,
                    seed=cohort.seeds[0],
                    fraction=0.5,
                    folds=folds,
                    checkpoints={0: loaded},
                    encoded=encoded,
                    all_states=cohort.states,
                    probes=probes.features,
                    tree=tree,
                    hard_reserve=cohort.hard_reserve,
                    reference_budget=_reference_budget(tree),
                    device_name="cpu",
                    ppo_threshold=float(protocol["evaluation"]["deterministic_threshold"]),
                    dual_pace_lr=float(config["ecp"].get("dual_pace_lr", 0.15)),
                )
                assert len(rows) == 4
    path = output / "smoke.json"
    _write_json(path, {"completed": len(RUN_SPECS), "tasks_per_smoke": 4, "device": "cpu"})
    return path


def _train_and_replay(
    config: dict[str, Any],
    protocol: dict[str, Any],
    cohort: Cohort,
    encoded: Any,
    probes: ProbeBundle,
    output: Path,
    workflow_id: str,
    *,
    device: str,
    resume: bool,
) -> list[dict[str, Any]]:
    resolved_device = select_device(device).type
    fractions = [float(f) for f in protocol["evaluation"]["budget_fractions"]]
    total_jobs = len(RUN_SPECS) * len(cohort.seeds) * int(protocol["reproducibility"]["folds"])
    job_bar = tqdm(
        total=total_jobs,
        desc="ECP CV runs",
        unit="fold",
        dynamic_ncols=True,
    )
    checkpoints_by_spec: dict[tuple[str, int], dict[int, ECPPolicyCheckpoint]] = defaultdict(dict)

    default_variant = str(config.get("default_variant", "no_anchor"))
    for spec_name, spec_variant, use_probes, cp3_only in RUN_SPECS:
        variant = default_variant if config.get("default_variant") else spec_variant
        for seed in cohort.seeds:
            for fold in range(int(protocol["reproducibility"]["folds"])):
                train_rows = _rows_for_keys(
                    cohort.tree, {k for k in cohort.tree.task_keys if cohort.folds[k] != fold}
                )
                train_tree = cohort.tree.subset(train_rows)
                fold_ref = _reference_budget(train_tree)
                ckpt_dir = output / "checkpoints" / spec_name / f"seed_{seed}" / f"fold_{fold}"
                ckpt_path = ckpt_dir / "model.pt"
                last_path = ckpt_dir / "last.pt"
                if resume and ckpt_path.is_file():
                    ckpt = ECPPolicyCheckpoint.load(ckpt_path)
                    if (
                        ckpt.algorithm != spec_name
                        or ckpt.use_probes != use_probes
                        or ckpt.cp3_only != cp3_only
                    ):
                        raise ValueError(f"Incompatible ECP checkpoint at {ckpt_path}")
                else:
                    ckpt = train_ecp_policy(
                        algorithm=spec_name,
                        settings=config["ecp"],
                        experiment_id=workflow_id,
                        all_states=cohort.states,
                        encoded=encoded,
                        probes=probes.features,
                        train_tree=train_tree,
                        params={**protocol["model"], **config["ecp"]},
                        optimization=protocol["optimization"],
                        anchor=protocol["anchor"],
                        variant=variant,
                        use_probes=use_probes,
                        cp3_only=cp3_only,
                        reference_budget=fold_ref,
                        eval_fractions=fractions,
                        seed=seed,
                        fold=fold,
                        device_name=resolved_device,
                        deterministic=bool(protocol["reproducibility"]["deterministic_torch"]),
                        checkpoint_path=ckpt_path,
                        last_path=last_path,
                        resume=resume,
                        progress=protocol.get("monitoring", {"tqdm": True}),
                    )
                checkpoints_by_spec[(spec_name, seed)][fold] = ckpt
                job_bar.update(1)
    job_bar.close()

    # Strict held-out replay across all eval policies, seeds, and budget fractions
    full_ref = _reference_budget(cohort.tree)
    replay_jobs = len(EVAL_POLICIES) * len(cohort.seeds) * len(fractions)
    replay_bar = tqdm(total=replay_jobs, desc="ECP strict replay", unit="run", dynamic_ncols=True)
    all_rows: list[dict[str, Any]] = []
    for policy_label, spec_name, mode in EVAL_POLICIES:
        for seed in cohort.seeds:
            ckpts = checkpoints_by_spec[(spec_name, seed)]
            for fraction in fractions:
                rows = strict_ecp_replay(
                    policy_label=policy_label,
                    mode=mode,
                    seed=seed,
                    fraction=fraction,
                    folds=cohort.folds,
                    checkpoints=ckpts,
                    encoded=encoded,
                    all_states=cohort.states,
                    probes=probes.features,
                    tree=cohort.tree,
                    hard_reserve=cohort.hard_reserve,
                    reference_budget=full_ref,
                    device_name=resolved_device,
                    ppo_threshold=float(protocol["evaluation"]["deterministic_threshold"]),
                    dual_pace_lr=float(config["ecp"].get("dual_pace_lr", 0.15)),
                )
                all_rows.extend(_add_cost(row, cohort) for row in rows)
                replay_bar.update(1)
    replay_bar.close()
    _write_csv(output / "tables/ecp_task_results.csv", all_rows)
    return all_rows


def _load_comparison_baselines(
    config: dict[str, Any], protocol: dict[str, Any], cohort: Cohort
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    qwen_root = Path(protocol["output"]["root"])
    for row in _baseline_rows(cohort, qwen_root):
        if row["policy"] == "Fixed CP3":
            rows.append({**row, "policy": "Always CP3"})
        elif row["policy"] == DIRECT:
            rows.append({**row, "policy": "Direct Solve"})
        elif row["variant"] == "cp3_anchor":
            rows.append({**row, "policy": "EXACT (Qwen3, cp3_anchor)"})
    ppo_root = Path(config["rl_baseline_root"]) / "runs" / "qwen3" / "ppo"
    if (ppo_root / "tables/deterministic_task_results.csv").is_file():
        for row in _csv(ppo_root / "tables/deterministic_task_results.csv"):
            if row["variant"] == "cp3_anchor":
                rows.append({**_add_cost(row, cohort), "policy": "PPO (Qwen3, cp3_anchor)"})
    paper_csv = Path(
        config.get(
            "paper_baselines_csv",
            "results/darc_qwen38_paper_baselines_500/tables/task_results.csv",
        )
    )
    paper_set = frozenset(PAPER_BASELINE_POLICIES)
    if paper_csv.is_file():
        for row in _csv(paper_csv):
            if row["policy"] in paper_set:
                rows.append(_add_cost(row, cohort))
    return rows


def _write_report(
    output: Path,
    ecp_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    probes: ProbeBundle,
    cohort: Cohort,
    repetitions: int,
) -> Path:
    all_rows = [*ecp_rows, *baseline_rows]
    groups: dict[tuple[str, float], dict[tuple[int, str], dict[str, Any]]] = defaultdict(dict)
    for row in all_rows:
        groups[(row["policy"], float(row["budget_fraction"]))][
            (int(row["seed"]), row["task_key"])
        ] = row

    keys = cohort.tree.task_keys
    datasets = cohort.tree.datasets
    seeds = list(cohort.seeds)
    rng = np.random.default_rng(seeds[0])
    draws = []
    for ds in sorted(set(datasets)):
        idx = np.flatnonzero(np.asarray(datasets) == ds)
        n = len(idx)
        draws.append((idx, rng.multinomial(n, np.full(n, 1.0 / n), size=repetitions)))

    summary: list[dict[str, Any]] = []
    per_task: dict[tuple[str, float], np.ndarray] = {}
    for (policy, fraction), by_key in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        aligned = [[by_key[s, k] for k in keys] for s in seeds]
        corr = np.asarray([[int(r["correct"]) for r in batch] for batch in aligned]) * 100.0
        per_task[(policy, fraction)] = corr.mean(axis=0)
        low, high = _interval(per_task[(policy, fraction)], draws)
        t_tok = [sum(int(r["teacher_tokens"]) for r in batch) for batch in aligned]
        tot_tok = [sum(int(r["total_tokens"]) for r in batch) for batch in aligned]
        cp1 = float(np.mean([sum(int(r.get("cp1_calls", 0)) for r in batch) for batch in aligned]))
        cp2 = float(np.mean([sum(int(r.get("cp2_calls", 0)) for r in batch) for batch in aligned]))
        cp3 = float(np.mean([sum(int(r.get("cp3_calls", 0)) for r in batch) for batch in aligned]))
        helpful = float(np.mean([sum(int(r.get("helpful_calls", 0)) for r in batch) for batch in aligned]))
        harmful = float(np.mean([sum(int(r.get("harmful_calls", 0)) for r in batch) for batch in aligned]))
        summary.append(
            {
                "policy": policy,
                "budget_fraction": fraction,
                "budget_tokens": cohort.budgets[fraction],
                "accuracy_pct": float(corr.mean()),
                "ci_low_pct": low,
                "ci_high_pct": high,
                "seed_sd_pp": float(corr.mean(axis=1).std(ddof=1)) if len(seeds) > 1 else 0.0,
                "teacher_tokens": float(np.mean(t_tok)),
                "total_tokens": float(np.mean(tot_tok)),
                "cp1_calls": cp1,
                "cp2_calls": cp2,
                "cp3_calls": cp3,
                "helpful_calls": helpful,
                "harmful_calls": harmful,
            }
        )

    summary.sort(key=lambda r: (r["budget_tokens"], -r["accuracy_pct"], r["teacher_tokens"], r["policy"]))
    _write_csv(output / "tables/accuracy_cost.csv", summary)

    references = (
        "Always CP3",
        "Direct Solve",
        "PPO (Qwen3, cp3_anchor)",
        *PAPER_BASELINE_POLICIES,
        "ECP-Alloc · CP3-only",
        "ECP-Alloc · No-Probes",
    )
    paired: list[dict[str, Any]] = []
    for fraction in sorted(cohort.budgets):
        for ref_name in references:
            ref_key = (ref_name, fraction)
            if ref_key not in per_task:
                continue
            ref_row = next(r for r in summary if r["policy"] == ref_name and r["budget_fraction"] == fraction)
            for policy_label, _, _ in EVAL_POLICIES:
                if policy_label == ref_name:
                    continue
                cand_key = (policy_label, fraction)
                if cand_key not in per_task:
                    continue
                diff = per_task[cand_key] - per_task[ref_key]
                lo, hi = _interval(diff, draws)
                cand_row = next(
                    r for r in summary if r["policy"] == policy_label and r["budget_fraction"] == fraction
                )
                paired.append(
                    {
                        "budget_fraction": fraction,
                        "budget_tokens": cohort.budgets[fraction],
                        "policy": policy_label,
                        "reference": ref_name,
                        "gain_pp": float(diff.mean()),
                        "ci_low_pp": lo,
                        "ci_high_pp": hi,
                        "teacher_tokens_saved": ref_row["teacher_tokens"] - cand_row["teacher_tokens"],
                    }
                )
    _write_csv(output / "tables/paired_vs_baselines.csv", paired)

    # Plot Pareto frontier (Accuracy vs Teacher tokens)
    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=180)
    styles = {
        "ECP-Alloc (Ours)": ("#0b7285", "o", "-"),
        "ECP-PPO (Ours)": ("#1c7ed6", "s", "-"),
        "ECP-Alloc · CP3-only": ("#5c940d", "^", "--"),
        "ECP-Alloc · No-Probes": ("#ae3ec9", "v", ":"),
        "EXACT (Qwen3, cp3_anchor)": ("#495057", "P", "--"),
        "PPO (Qwen3, cp3_anchor)": ("#868e96", "X", ":"),
        "Always CP3": ("#212529", "D", "-."),
        "SeVRA-style Recoverability LR": ("#e67700", "<", "--"),
        "LatentGate-style Semantic Probe": ("#c92a2a", ">", ":"),
        "EvoRoute-style Experience TS": ("#a61e4d", "p", "-."),
        "VOI · budget-penalized": ("#5f3dc4", "h", "--"),
        "VOI · cost-normalized": ("#7048e8", "d", ":"),
    }
    for policy_name, (color, marker, ls) in styles.items():
        pts = [r for r in summary if r["policy"] == policy_name]
        if not pts:
            continue
        pts.sort(key=lambda r: r["teacher_tokens"])
        ax.plot(
            [r["teacher_tokens"] / 1e6 for r in pts],
            [r["accuracy_pct"] for r in pts],
            marker=marker,
            linestyle=ls,
            color=color,
            linewidth=2.2 if "Ours" in policy_name else 1.2,
            alpha=1.0 if ("Ours" in policy_name or policy_name == "Always CP3") else 0.78,
            label=policy_name,
        )
    direct_pts = [r for r in summary if r["policy"] == "Direct Solve"]
    if direct_pts:
        ax.scatter(
            [direct_pts[0]["teacher_tokens"] / 1e6],
            [direct_pts[0]["accuracy_pct"]],
            color="#d9480f",
            marker="*",
            s=160,
            zorder=5,
            label="Direct Solve (27B)",
        )
    ax.set_xlabel("Actual Teacher Tokens (Millions)")
    ax.set_ylabel("Task Accuracy (%)")
    ax.set_title("ECP Full-Tree vs All Baselines (500 Tasks, 5-Fold CV × 3 Seeds)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower right", ncol=2)
    fig.tight_layout()
    fig_path = output / "figures/ecp_pareto_frontier.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    fig.savefig(output / "figures/ecp_pareto_frontier.pdf")
    plt.close(fig)

    # Markdown report
    lines = [
        "# ECP Full-Tree Evaluation (500 Tasks, 5-Fold CV × 3 Seeds)",
        "",
        "## Public Symbolic & Execution Probe Audit (CP3 `SS`)",
        f"- Probe states: {probes.audit['states']} × {probes.audit['probe_dim']} features "
        f"(extracted in {probes.audit['elapsed_seconds']}s)",
    ]
    ss = probes.audit["cp3_ss_summary"]
    lines.extend(
        [
            f"- Syntax errors at CP3: {ss['syntax_error_count']} (SSS passed: {ss['syntax_error_sss_pass']}, "
            f"rescued by SSV: {ss['syntax_error_ssv_rescued']})",
            f"- Public test available: {ss['public_avail_count']} | Failed public tests: {ss['public_fail_count']} "
            f"(SSS passed: {ss['public_fail_sss_pass']}, rescued by SSV: {ss['public_fail_ssv_rescued']}) | "
            f"Passed public tests: {ss['public_pass_count']} (SSS passed: {ss['public_pass_sss_pass']}, "
            f"SSV net gain: {ss['public_pass_ssv_gain']:+d})",
            "",
            "## Full-Budget & Direct-Solve-Matched Accuracy–Cost Summary",
            "",
            "| Budget Cap | Policy | Accuracy (95% CI) | Teacher Tokens | Total Tokens | CP1/CP2/CP3 | H / Harm |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary:
        if row["budget_fraction"] not in (0.25, 0.2662243409761976, 0.5, 1.0):
            continue
        if row["policy"] == "Direct Solve" and row["budget_fraction"] != 1.0:
            continue
        lines.append(
            f"| {row['budget_tokens']:,} | {row['policy']} | "
            f"{row['accuracy_pct']:.2f}% [{row['ci_low_pct']:.2f}, {row['ci_high_pct']:.2f}] | "
            f"{row['teacher_tokens']:,.0f} | {row['total_tokens']:,.0f} | "
            f"{row['cp1_calls']:.1f}/{row['cp2_calls']:.1f}/{row['cp3_calls']:.1f} | "
            f"{row['helpful_calls']:.1f} / {row['harmful_calls']:.1f} |"
        )
    report_path = output / "report/ecp_comparison.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_ecp(
    config_path: Path,
    *,
    mode: str,
    device: str = "cuda",
    resume: bool = True,
    max_probe_workers: int = 8,
) -> Path:
    config = _yaml(config_path)
    protocol = _yaml(Path(config["protocol_config"]))
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)

    cohort = _read_cohort(
        protocol,
        {
            "policy_baseline_root": protocol["output"]["root"],
            "accounting_csv": config["accounting_csv"],
            "direct_solve_reference_tokens": int(config["direct_solve_reference_tokens"]),
        },
    )
    groups, _, _, _, _ = _load(protocol)
    probes = extract_or_load_fulltree_probes(
        groups,
        cohort.states,
        output / "probe_cache",
        split=str(config.get("probe_split", "qwen38_500")),
        max_workers=max_probe_workers,
        use_tqdm=True,
    )
    cache_dir = Path(protocol["output"]["root"]) / "embedding_cache"
    encoded, _ = encode_or_load(
        [state.encoder_example for state in cohort.states],
        split=str(protocol["data"]["embedding_cache_split"]),
        config=protocol["semantic_encoder"],
        cache_dir=cache_dir,
    )
    workflow_id = hashlib.sha256(
        json.dumps({"config": config, "protocol": protocol}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if mode == "probes":
        return output / "probe_cache" / f"probes_{config.get('probe_split', 'qwen38_500')}_audit.json"
    if mode == "smoke":
        return _smoke(config, protocol, cohort, encoded, probes, output, workflow_id)

    if mode in ("train", "all"):
        ecp_rows = _train_and_replay(
            config,
            protocol,
            cohort,
            encoded,
            probes,
            output,
            workflow_id,
            device=device,
            resume=resume,
        )
    else:
        ecp_rows = _csv(output / "tables/ecp_task_results.csv")
        ecp_rows = [
            {
                **row,
                "seed": int(row["seed"]),
                "budget_fraction": float(row["budget_fraction"]),
                "correct": int(row["correct"]),
                "teacher_tokens": int(row["teacher_tokens"]),
                "student_tokens": int(row["student_tokens"]),
                "total_tokens": int(row["total_tokens"]),
                "cp1_calls": int(row["cp1_calls"]),
                "cp2_calls": int(row["cp2_calls"]),
                "cp3_calls": int(row["cp3_calls"]),
                "helpful_calls": int(row["helpful_calls"]),
                "harmful_calls": int(row["harmful_calls"]),
            }
            for row in ecp_rows
        ]
    baseline_rows = _load_comparison_baselines(config, protocol, cohort)
    return _write_report(
        output,
        ecp_rows,
        baseline_rows,
        probes,
        cohort,
        int(protocol["reproducibility"]["bootstrap_repetitions"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ECP Full-Tree experiment.")
    parser.add_argument("--config", type=Path, default=Path("configs/darc_qwen38_fulltree_ecp_500.yaml"))
    parser.add_argument("--mode", choices=("probes", "smoke", "train", "report", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--probe-workers", type=int, default=8)
    args = parser.parse_args()
    result = run_ecp(
        args.config,
        mode=args.mode,
        device=args.device,
        resume=not args.no_resume,
        max_probe_workers=args.probe_workers,
    )
    print(f"Completed ECP mode={args.mode}: {result}")


if __name__ == "__main__":
    main()
