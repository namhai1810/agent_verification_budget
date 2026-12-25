"""Generate publication-quality architecture and comparison diagrams for src/ecp_model.md."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    fc: str = "#f8f9fa",
    ec: str = "#495057",
    lw: float = 1.5,
    title_color: str = "#212529",
    sub_color: str = "#495057",
    title_size: float = 9.5,
    sub_size: float = 7.8,
) -> tuple[float, float, float, float]:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            cx,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            zorder=3,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
    return (x, y, w, h)


def _arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    *,
    color: str = "#495057",
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    lx_off: float = 0.0,
    ly_off: float = 0.0,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        mx = (start[0] + end[0]) / 2.0 + lx_off
        my = (start[1] + end[1]) / 2.0 + ly_off
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=5,
        )


def draw_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 8.8), dpi=200)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.968,
        "ECP Full-Tree Architecture: Execution Probes + Counterfactual DP + Online Primal-Dual VPT",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0b7285",
    )
    ax.text(
        0.5,
        0.935,
        "Zero-leakage public prefix state (CP1 Planner -> CP2 Coder -> CP3 Reviewer) | Teacher: Qwen3.8-27B | Student: Qwen2.5-Coder-7B",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#495057",
    )

    # Column 1: Inputs (x = 0.02 .. 0.25)
    _box(
        ax, 0.02, 0.74, 0.23, 0.14,
        "4 Frozen Text Embeddings",
        "Qwen3-Emb-0.6B (4 x 1024-d)\ntask | artifact | history | role + metadata",
        fc="#edf2ff", ec="#3b5bdb", title_color="#1c3faa",
    )
    _box(
        ax, 0.02, 0.52, 0.23, 0.17,
        "Pillar 1: 64 Symbolic & Exec Probes",
        "0 Teacher tokens (no hidden tests)\n6 regime | 11 CP1 plan | 25 AST/CFG\n12 Sandbox Exec/Spec | 10 CP2->CP3 delta",
        fc="#e6fcf5", ec="#0ca678", title_color="#087f5b",
    )
    _box(
        ax, 0.02, 0.34, 0.23, 0.13,
        "Downstream Dependencies",
        "3 / 2 / 1 consumer embeddings\n(1024-d each + padding mask)",
        fc="#edf2ff", ec="#3b5bdb", title_color="#1c3faa",
    )
    _box(
        ax, 0.02, 0.18, 0.23, 0.11,
        "Action History (2 slots)",
        "Pad / Skip / Verify -> 2x32 -> 64-d",
        fc="#f8f9fa", ec="#868e96",
    )
    _box(
        ax, 0.02, 0.04, 0.23, 0.10,
        "Budget State (3 scalars)",
        "[A/B_ref, log(1+A)/log(1+B_ref), clip]",
        fc="#fff4e6", ec="#e8590c", title_color="#d9480f",
    )

    # Column 2: State Fusion + Probe Gating + Attention (x = 0.29 .. 0.49)
    _box(
        ax, 0.29, 0.74, 0.20, 0.14,
        "State Fusion MLP",
        "4x Linear(1024->128) + LN + GELU\nconcat(512 + meta) -> 128-d",
        fc="#f1f3f5", ec="#495057",
    )
    _box(
        ax, 0.29, 0.54, 0.20, 0.14,
        "Probe Encoder & Gate",
        "MLP(64->64->128)\nstate + sigmoid(gate)*probe -> LN",
        fc="#e6fcf5", ec="#0ca678", title_color="#087f5b",
    )
    _box(
        ax, 0.29, 0.36, 0.20, 0.14,
        "Downstream Cross-Attn",
        "4-Head MHA + Context Gate\nSemantic Trunk (128 -> 64-d)",
        fc="#e7f5ff", ec="#1c7ed6", title_color="#1864ab",
    )
    _box(
        ax, 0.29, 0.18, 0.20, 0.11,
        "Action Projection",
        "2x32 Embedding -> Linear (64-d)",
        fc="#f8f9fa", ec="#868e96",
    )
    _box(
        ax, 0.29, 0.04, 0.20, 0.10,
        "Budget Projection",
        "Linear(3->64) + LN + GELU",
        fc="#fff4e6", ec="#e8590c", title_color="#d9480f",
    )

    # Column 3: Dual Trunks (x = 0.54 .. 0.74)
    _box(
        ax, 0.54, 0.62, 0.21, 0.22,
        "Branch A: Budget-Conditioned\nActor-Critic (Joint Trunk)",
        "concat(semantic 64, action 64, budget 64)\n-> MLP(192 -> 128 -> 64)\nOutputs: policy logits, critic V_util",
        fc="#e7f5ff", ec="#1c7ed6", title_color="#1864ab",
    )
    _box(
        ax, 0.54, 0.16, 0.21, 0.32,
        "Branch B: Budget-Free\nCounterfactual Trunk (cf_trunk)",
        "concat(semantic 64, action 64)\n-> MLP(128 -> 128 -> 64, dropout 0.25)\n(Updated 1x/batch/epoch, LS=0.05)\n\n5 Decomposed Heads:\n1. Q_skip   2. Q_verify\n3. P(helpful)  4. P(harmful)\n5. log_cost (pred Teacher tokens)",
        fc="#fff9db", ec="#f08c00", title_color="#e67700",
    )

    # Column 4: DP Training & Online Primal-Dual Replay (x = 0.79 .. 0.98)
    _box(
        ax, 0.79, 0.58, 0.19, 0.28,
        "Pillar 2: Tree-Exact\nCounterfactual DP",
        "Backward DP over Full-8 tree\n(SS,SV,VS,VV -> S,V -> Root)\n\nExact targets (0 rollout var):\n- Q_acc_S, Q_acc_V, V_util\n- coupled_helpful / harmful\n- Reach-weighted PPO\n+ cp3_anchor [0.08,0.08,0.85]",
        fc="#f3f0ff", ec="#7950f2", title_color="#5f3dc4",
    )
    _box(
        ax, 0.79, 0.12, 0.19, 0.38,
        "Pillar 3: Online Primal-Dual\nVPT Replay (ECP-Alloc)",
        "delta_v = 0.5*(Q_V - Q_S)\n  + 0.5*(P_help - gamma*P_harm)\nVPT = delta_v / (pred_tok / 1000)\n\n1. Train-fold calibration:\n   (net_gain_floor, lambda_0)\n2. Held-out strict replay:\n   Verify iff delta_v > floor\n   AND VPT >= lambda_t\n   AND rem >= 30k reserve\n3. Online pace update:\n   lambda_t += lr * pace_err",
        fc="#e3fafc", ec="#0b7285", title_color="#0b7285",
    )

    # Arrows
    _arrow(ax, (0.25, 0.81), (0.29, 0.81))
    _arrow(ax, (0.39, 0.74), (0.39, 0.68))
    _arrow(ax, (0.25, 0.60), (0.29, 0.60))
    _arrow(ax, (0.39, 0.54), (0.39, 0.50))
    _arrow(ax, (0.25, 0.42), (0.29, 0.42))
    _arrow(ax, (0.25, 0.235), (0.29, 0.235))
    _arrow(ax, (0.25, 0.09), (0.29, 0.09))

    _arrow(ax, (0.49, 0.45), (0.54, 0.72), "semantic", color="#1864ab", ly_off=0.025)
    _arrow(ax, (0.49, 0.40), (0.54, 0.36), "semantic", color="#e67700", ly_off=0.02)

    _arrow(ax, (0.49, 0.25), (0.54, 0.67), "actions", color="#868e96", lx_off=-0.01, ly_off=0.04)
    _arrow(ax, (0.49, 0.22), (0.54, 0.24), "actions", color="#868e96", ly_off=-0.02)
    _arrow(ax, (0.49, 0.09), (0.54, 0.63), "budget", color="#d9480f", rad=0.14, lx_off=0.01, ly_off=-0.12)

    _arrow(ax, (0.75, 0.73), (0.79, 0.73), "probs,\nV", color="#5f3dc4")
    _arrow(ax, (0.79, 0.65), (0.75, 0.38), "exact Q,\nhelp/harm", color="#5f3dc4", ls="--", lx_off=0.01)
    _arrow(ax, (0.75, 0.30), (0.79, 0.30), "5 cf_heads", color="#0b7285", ly_off=0.025)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / "ecp_architecture_diagram.png", dpi=200)
    fig.savefig(out_dir / "ecp_architecture_diagram.pdf")
    plt.close(fig)


def draw_comparison(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left panel: Accuracy vs Teacher Tokens comparing DARCV, ECP v1, ECP v2, Always CP3, PPO, Direct, Oracle
    darcv_csv = Path("results/darc_qwen38_fulltree_value_500/tables/accuracy_cost.csv")
    ecpv1_csv = Path("results/darc_qwen38_fulltree_ecp_500/tables/accuracy_cost.csv")
    ecpv2_csv = Path("results/darc_qwen38_fulltree_ecp_v2_500/tables/accuracy_cost.csv")

    def _load_series(path: Path) -> dict[str, list[tuple[float, float]]]:
        out: dict[str, list[tuple[float, float]]] = {}
        if not path.is_file():
            return out
        with path.open() as f:
            for row in csv.DictReader(f):
                out.setdefault(row["policy"], []).append(
                    (float(row["teacher_tokens"]) / 1e6, float(row["accuracy_pct"]))
                )
        return out

    s_darcv = _load_series(darcv_csv)
    s_v1 = _load_series(ecpv1_csv)
    s_v2 = _load_series(ecpv2_csv)

    plot_specs = [
        (s_v2, "ECP-PPO (Ours)", "ECP-PPO v2 (62.53% at 2.74M)", "#0b7285", "o", "-", 2.5),
        (s_v2, "ECP-Alloc (Ours)", "ECP-Alloc v2 (51.07% at 0.94M)", "#1098ad", "s", "--", 2.0),
        (s_v1, "ECP-PPO (Ours)", "ECP-PPO v1 (60.00% at 4.79M)", "#74c0fc", "s", ":", 1.6),
        (s_v1, "ECP-Alloc (Ours)", "ECP-Alloc v1 (52.20% at 1.10M)", "#38d9a9", "^", ":", 1.6),
        (s_darcv, "Full-Tree Value Learning · attention", "DARCV · Full-Tree attention", "#e8590c", "D", "-.", 1.9),
        (s_darcv, "Selective CP3 Value Learning", "DARCV · Selective CP3", "#f08c00", "P", ":", 1.6),
        (s_v2, "PPO (Qwen3, cp3_anchor)", "DARC PPO + cp3_anchor", "#868e96", "X", ":", 1.6),
        (s_v2, "Always CP3", "Always CP3 (SSV = 62.20%)", "#212529", "d", "-.", 1.8),
    ]
    for src, key, label, color, marker, ls, lw in plot_specs:
        pts = sorted(set(src.get(key, [])))
        if not pts:
            continue
        ax1.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker=marker,
            linestyle=ls,
            color=color,
            linewidth=lw,
            markersize=6,
            label=label,
        )
    # Direct Solve & Offline Oracle reference points
    ax1.scatter([1.917049], [59.20], color="#d9480f", marker="*", s=180, zorder=6, label="Direct Solve (59.20%, 1.92M)")
    ax1.scatter([0.924338], [71.40], color="#2b8a3e", marker="*", s=200, zorder=6, label="Offline Oracle (71.40%, 0.92M)")
    ax1.axhline(62.20, color="#212529", linestyle="--", alpha=0.35, linewidth=1.0)
    ax1.annotate(
        "ECP-PPO v2: 62.53%\n(> Always CP3 62.20%)",
        xy=(2.742, 62.53),
        xytext=(3.05, 65.2),
        fontsize=8.2,
        color="#0b7285",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#0b7285", lw=1.2),
    )
    ax1.annotate(
        "ECP-Alloc v2 stuck\nat 0.94M (is_binding=0)",
        xy=(0.940, 51.07),
        xytext=(1.35, 45.2),
        fontsize=8.0,
        color="#1098ad",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1098ad", lw=1.2),
    )
    ax1.set_title("Accuracy vs Teacher Tokens (500 Tasks, 5-Fold CV x 3 Seeds)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Actual Teacher Tokens (Millions)")
    ax1.set_ylabel("Task Accuracy (%)")
    ax1.set_ylim(38, 74)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.6, loc="lower right")

    # Right panel: Probe expansion breakdown (v1 40 -> v2 64)
    groups = [
        "Regime &\nDataset",
        "CP1 Plan &\nContract",
        "Code AST/CFG\n& Contract",
        "Sandbox Exec\n& BCB Spec",
        "CP2 -> CP3\nDelta",
    ]
    v1_counts = [6, 6, 11, 7, 10]
    v2_added = [0, 5, 14, 5, 0]
    y_pos = range(len(groups))
    ax2.barh(y_pos, v1_counts, color="#74c0fc", edgecolor="#1c7ed6", label="ECP v1 (40 probes)")
    ax2.barh(y_pos, v2_added, left=v1_counts, color="#38d9a9", edgecolor="#087f5b", label="ECP v2 added (+24 probes)")
    for i, (b, a) in enumerate(zip(v1_counts, v2_added)):
        total = b + a
        txt = f"{b} -> {total}" if a > 0 else f"{total}"
        ax2.text(total + 0.5, i, txt, va="center", fontsize=8.8, fontweight="bold", color="#212529")
    ax2.set_yticks(list(y_pos))
    ax2.set_yticklabels(groups, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 31)
    ax2.set_xlabel("Number of Zero-Teacher-Token Probes")
    ax2.set_title("Probe Feature Upgrade: ECP v1 (40) -> ECP v2 (64)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "ecp_vs_darcv_comparison.png", dpi=200)
    fig.savefig(out_dir / "ecp_vs_darcv_comparison.pdf")
    plt.close(fig)


def draw_dp_and_replay(out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    for ax in (ax1, ax2):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

    # Left panel: Tree-Exact Counterfactual DP
    ax1.text(
        0.5, 0.95, "Tree-Exact Counterfactual DP (Full-8 Backward Pass)",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color="#5f3dc4",
    )
    _box(ax1, 0.34, 0.77, 0.32, 0.11, "Depth 0: Root '' (CP1)", "adv_V = Q_util_V - V_util", fc="#f3f0ff", ec="#7950f2", title_color="#5f3dc4", title_size=8.8, sub_size=7.4)
    _box(ax1, 0.12, 0.56, 0.30, 0.11, "Depth 1: 'S' (CP2)", "p_S = pi('S'), reach = 1-p_root", fc="#edf2ff", ec="#3b5bdb", title_color="#1c3faa", title_size=8.6, sub_size=7.2)
    _box(ax1, 0.58, 0.56, 0.30, 0.11, "Depth 1: 'V' (CP2)", "p_V = pi('V'), reach = p_root", fc="#edf2ff", ec="#3b5bdb", title_color="#1c3faa", title_size=8.6, sub_size=7.2)

    for bx, name in ((0.03, "SS"), (0.27, "SV"), (0.52, "VS"), (0.76, "VV")):
        _box(ax1, bx, 0.33, 0.21, 0.12, f"Depth 2: '{name}'", "Q_S=Y_S, Q_V=Y_V\nhelp/harm=[Y_V-Y_S]+", fc="#e6fcf5", ec="#0ca678", title_color="#087f5b", title_size=8.4, sub_size=7.0)

    _box(
        ax1, 0.04, 0.06, 0.92, 0.16,
        "8 Cached Leaves (SSS, VSS, SVS, SSV, VVS, VSV, SVV, VVV)",
        "Each trajectory stores binary correctness Y_tau and Teacher edge tokens C_edge\nTargets: Q_acc_S/V, coupled_helpful, coupled_harmful, Reach-Weighted PPO Surrogate",
        fc="#f8f9fa", ec="#495057", title_size=8.8, sub_size=7.5,
    )

    _arrow(ax1, (0.27, 0.67), (0.43, 0.77), "Skip", color="#5f3dc4")
    _arrow(ax1, (0.73, 0.67), (0.57, 0.77), "Verify", color="#5f3dc4")
    _arrow(ax1, (0.135, 0.45), (0.22, 0.56), "S", color="#3b5bdb")
    _arrow(ax1, (0.375, 0.45), (0.32, 0.56), "V", color="#3b5bdb")
    _arrow(ax1, (0.625, 0.45), (0.68, 0.56), "S", color="#3b5bdb")
    _arrow(ax1, (0.865, 0.45), (0.78, 0.56), "V", color="#3b5bdb")
    for bx in (0.135, 0.375, 0.625, 0.865):
        _arrow(ax1, (bx, 0.22), (bx, 0.33), color="#0ca678")

    # Right panel: Online Primal-Dual VPT Replay
    ax2.text(
        0.5, 0.95, "Online Primal-Dual VPT Replay (strict_ecp_replay)",
        ha="center", va="center", fontsize=11.2, fontweight="bold", color="#0b7285",
    )
    _box(
        ax2, 0.08, 0.74, 0.84, 0.14,
        "1. Train-Fold Shadow Price Calibration (Zero Held-Out Leakage)",
        "_calibrate_shadow_prices -> (net_gain_floor, lambda_0 = vpt_threshold, is_binding)",
        fc="#fff9db", ec="#f08c00", title_color="#e67700", title_size=8.8, sub_size=7.4,
    )
    _box(
        ax2, 0.08, 0.52, 0.84, 0.15,
        "2. Held-Out Batched Counterfactual Scoring (Budget-Free cf_heads)",
        "delta_v = 0.5*(Q_V - Q_S) + 0.5*(P_help - gamma*P_harm)\nVPT = delta_v / max(pred_tokens / 1000, 0.25)",
        fc="#e3fafc", ec="#0b7285", title_color="#0b7285", title_size=8.8, sub_size=7.4,
    )
    _box(
        ax2, 0.08, 0.29, 0.84, 0.16,
        "3. Strict Sequential Admission Gate (Global 30k Reserve)",
        "Verify (V) iff delta_v > net_gain_floor AND VPT >= lambda_t AND rem >= 30,000\nElse Skip (S) with 0 Teacher tokens",
        fc="#edf2ff", ec="#3b5bdb", title_color="#1c3faa", title_size=8.8, sub_size=7.4,
    )
    _box(
        ax2, 0.08, 0.06, 0.84, 0.15,
        "4. Online Primal-Dual Pacing Update (if is_binding)",
        "pace_error = (spent_so_far - expected_spent) / total_budget\nlambda_t <- clip(lambda_t + dual_pace_lr * pace_error)",
        fc="#e6fcf5", ec="#0ca678", title_color="#087f5b", title_size=8.8, sub_size=7.4,
    )
    _arrow(ax2, (0.5, 0.74), (0.5, 0.67), color="#f08c00")
    _arrow(ax2, (0.5, 0.52), (0.5, 0.45), color="#0b7285")
    _arrow(ax2, (0.5, 0.29), (0.5, 0.21), color="#3b5bdb")
    _arrow(ax2, (0.92, 0.135), (0.92, 0.37), "next task", color="#0ca678", rad=-0.35, lx_off=0.01)

    fig.tight_layout()
    fig.savefig(out_dir / "ecp_dp_and_primal_dual.png", dpi=200)
    fig.savefig(out_dir / "ecp_dp_and_primal_dual.pdf")
    plt.close(fig)


def draw_overview(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.2, 4.4), dpi=200)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.92,
        "ECP High-Level Pipeline: From Public Workflow Prefix to Budget-Optimal Teacher Call",
        ha="center", va="center", fontsize=12.8, fontweight="bold", color="#0b7285",
    )
    ax.text(
        0.5, 0.83,
        "3-Stage Student Workflow (Qwen2.5-Coder-7B): CP1 Planner -> CP2 Coder -> CP3 Reviewer | Teacher: Qwen3.8-27B-FP8",
        ha="center", va="center", fontsize=8.8, color="#495057",
    )

    _box(
        ax, 0.02, 0.28, 0.19, 0.44,
        "1. Observable State s",
        "Public prompt + Student\nartifact up to prefix s\n(no hidden tests/cost)\n\n+ Qwen3-Emb (1024-d)\n+ 64 Exec/AST Probes",
        fc="#edf2ff", ec="#3b5bdb", title_color="#1c3faa", title_size=9.2, sub_size=7.6,
    )
    _box(
        ax, 0.26, 0.28, 0.22, 0.44,
        "2. Dual-Trunk Policy Net",
        "Probe Gate + Cross-Attn\n-> semantic h_sem (64-d)\n\nSplit into 2 trunks:\nA) joint(s, A): pi(V|s,A), V\nB) cf(s): Q_S, Q_V, Help,\n   Harm, pred_cost",
        fc="#e6fcf5", ec="#0ca678", title_color="#087f5b", title_size=9.2, sub_size=7.5,
    )
    _box(
        ax, 0.53, 0.28, 0.22, 0.44,
        "3. Tree-Exact Backward DP",
        "Exact backward pass on\nall 8 Full-8 leaves\n(0 rollout variance)\n\nComputes exact Q_util,\nadv(s,a), reach rho(s),\ncoupled Help / Harm",
        fc="#f3f0ff", ec="#7950f2", title_color="#5f3dc4", title_size=9.2, sub_size=7.5,
    )
    _box(
        ax, 0.79, 0.28, 0.19, 0.44,
        "4. Strict Global Replay",
        "ECP-PPO: pi(V|s,A)>=0.50\n(62.53% at 2.74M tok)\n\nECP-Alloc: delta_v>floor\n& VPT>=lambda_t, pacing\nlambda_t under 30k reserve",
        fc="#fff4e6", ec="#e8590c", title_color="#d9480f", title_size=9.2, sub_size=7.5,
    )

    _arrow(ax, (0.21, 0.50), (0.26, 0.50), "x(s), p(s)", color="#3b5bdb", ly_off=0.05)
    _arrow(ax, (0.48, 0.56), (0.53, 0.56), "train", color="#5f3dc4", ly_off=0.04)
    _arrow(ax, (0.53, 0.44), (0.48, 0.44), "targets", color="#5f3dc4", ls="--", ly_off=-0.05)
    _arrow(ax, (0.75, 0.50), (0.79, 0.50), "deploy", color="#0b7285", ly_off=0.05)

    _box(
        ax, 0.02, 0.04, 0.96, 0.14,
        "Key Intuition: Execution Probes expose runtime/AST bugs (0 Teacher tokens) + Tree DP removes sampling variance + Primal-Dual guards budget.",
        "", fc="#f8f9fa", ec="#adb5bd", title_color="#212529", title_size=8.6,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / "ecp_overview_pipeline.png", dpi=200)
    fig.savefig(out_dir / "ecp_overview_pipeline.pdf")
    plt.close(fig)


def main() -> None:
    out_dir = Path("results/darc_qwen38_fulltree_ecp_v2_500/figures")
    draw_overview(out_dir)
    draw_architecture(out_dir)
    draw_comparison(out_dir)
    draw_dp_and_replay(out_dir)
    print(f"Saved ECP diagrams to {out_dir}")


if __name__ == "__main__":
    main()
