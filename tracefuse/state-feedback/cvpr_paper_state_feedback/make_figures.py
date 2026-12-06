"""Generate 3 publication-grade vector PDF figures directly from verified Round-1 and Round-2 TSV/JSON artifacts."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
R1 = RESULTS / "screening"
R2 = RESULTS / "v2"
OUT = HERE

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
})


def read_tsv(path):
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=0.015, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color="#334155", lw=1.15, ls="-", rad=0.0, z=4):
    ax.annotate(
        "", xy=p1, xytext=p0,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.25",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=z,
    )


def make_arch_figure():
    """Figure 1: Attention-Driven Dual-Level State Feedback Architecture."""
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    C_NAVY = "#1E293B"
    C_BLUE = "#1D4ED8"
    C_TEAL = "#0F766E"
    C_AMBER = "#B45309"
    C_RED = "#B91C1C"
    C_SLATE = "#475569"

    # Column 1: Dual-Level Stateful Hybrid Retrieval
    box(ax, 0.012, 0.21, 0.275, 0.755, "#F8FAFC", C_NAVY, lw=1.1, r=0.018)
    box(ax, 0.022, 0.892, 0.255, 0.062, C_NAVY, C_NAVY, lw=0.6, r=0.012, z=3)
    ax.text(0.1495, 0.923, "1. Dual-Level Stateful Retrieval", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="white", zorder=4)

    box(ax, 0.026, 0.675, 0.118, 0.195, "#FFFFFF", "#64748B", lw=0.85, r=0.012, z=3)
    ax.text(0.085, 0.838, "BM25 Channel", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_NAVY, zorder=4)
    ax.text(0.085, 0.778, "Prob: $(b_L, c_L)$\n$\\rightarrow S_L$", ha="center", va="center", fontsize=5.9, color=C_SLATE, zorder=4)
    ax.text(0.085, 0.708, "Sparse: $\\mathbf{u}_L$\n$\\rightarrow F_L$ (gated)", ha="center", va="center", fontsize=5.9, color=C_TEAL, zorder=4)

    box(ax, 0.155, 0.675, 0.118, 0.195, "#FFFFFF", "#64748B", lw=0.85, r=0.012, z=3)
    ax.text(0.214, 0.838, "BGE Channel", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_NAVY, zorder=4)
    ax.text(0.214, 0.778, "Prob: $(b_D, c_D)$\n$\\rightarrow S_D$", ha="center", va="center", fontsize=5.9, color=C_SLATE, zorder=4)
    ax.text(0.214, 0.708, "Dense: $\\mathbf{u}_D$\n$\\rightarrow F_D$ (gated)", ha="center", va="center", fontsize=5.9, color=C_TEAL, zorder=4)

    # Strict p_switch isolation callout
    box(ax, 0.026, 0.485, 0.247, 0.145, "#FEF2F2", C_RED, lw=0.95, r=0.012, z=3)
    ax.text(0.1495, 0.592, "Strict $p_{\\mathrm{switch}}$ Isolation (Raw $q_t$ Only)", ha="center", va="center",
            fontsize=6.3, fontweight="bold", color=C_RED, zorder=4)
    ax.text(0.1495, 0.528, "Switch gate & gain use pure $q_t$;\n$\\mathbf{u}_L, \\mathbf{u}_D$ enter fresh $F_m$ only when $q_t$ is weak",
            ha="center", va="center", fontsize=5.65, color="#7F1D1D", zorder=4)

    # Prior Fusion + Adaptive Routing
    box(ax, 0.026, 0.235, 0.247, 0.205, "#EFF6FF", C_BLUE, lw=0.9, r=0.012, z=3)
    ax.text(0.1495, 0.402, "Prior Fusion & Adaptive Rerank", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(0.1495, 0.340, "$R_t = 0.35 P_L + 0.65 P_D \\rightarrow \\mathcal{C}_t$ (12 cand.)", ha="center", va="center",
            fontsize=5.8, color=C_NAVY, zorder=4)
    ax.text(0.1495, 0.275, "Fast route: 0-pass / 6-cand / 12-cand\n($-27.4\\%$ rerank tokens on E)", ha="center", va="center",
            fontsize=5.65, color=C_SLATE, zorder=4)

    arrow(ax, (0.085, 0.675), (0.085, 0.630), color=C_SLATE, lw=0.9)
    arrow(ax, (0.214, 0.675), (0.214, 0.630), color=C_SLATE, lw=0.9)
    arrow(ax, (0.1495, 0.485), (0.1495, 0.440), color=C_BLUE, lw=1.0)

    # Column 2: Single Frozen 4B Generator + Decode-Time Hook
    box(ax, 0.312, 0.21, 0.258, 0.755, "#EFF6FF", C_BLUE, lw=1.2, r=0.018)
    box(ax, 0.322, 0.892, 0.238, 0.062, C_BLUE, C_BLUE, lw=0.6, r=0.012, z=3)
    ax.text(0.441, 0.923, "2. Frozen 4B + Decode QK Hook", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="white", zorder=4)

    box(ax, 0.326, 0.695, 0.230, 0.172, "#FFFFFF", C_BLUE, lw=0.9, r=0.012, z=3)
    ax.text(0.441, 0.832, "Single-Pass Rank & Generate", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_NAVY, zorder=4)
    ax.text(0.441, 0.760, "Qwen3-4B-Instruct-2507 (BF16)\nTop-5 matched 100w excerpts $\\rightarrow a_t$\n(SDPA fast on all 36 layers)",
            ha="center", va="center", fontsize=5.75, color=C_SLATE, zorder=4)

    box(ax, 0.326, 0.425, 0.230, 0.228, "#DBEAFE", C_BLUE, lw=1.1, r=0.012, z=3)
    ax.text(0.441, 0.618, "Last-2-Layer Decode QK Hook", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_BLUE, zorder=4)
    ax.text(0.441, 0.545, "Predictive queries $Q_{\\tau}$ ($1\\times d$) $\\times$\ncached $K_{\\mathrm{ctx}}$ (GQA, Layers 34–35)",
            ha="center", va="center", fontsize=5.75, color=C_NAVY, zorder=4)
    ax.text(0.441, 0.464, "$\\mathbf{4.0\\times 10^{-7}}$ eager parity $\\cdot$ 3.5–4.1 ms\n0 extra forwards / 0 extra decode",
            ha="center", va="center", fontsize=5.75, fontweight="bold", color="#1E3A8A", zorder=4)

    box(ax, 0.326, 0.235, 0.230, 0.150, "#FFFBEB", C_AMBER, lw=0.95, r=0.012, z=3)
    ax.text(0.441, 0.348, "Refusal Freeze Safety Guard", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_AMBER, zorder=4)
    ax.text(0.441, 0.280, "If $a_t$ abstains ('Insufficient evidence'):\nfreeze $(b_m, c_m)$ and $(\\mathbf{u}_L, \\mathbf{u}_D)$",
            ha="center", va="center", fontsize=5.7, color="#78350F", zorder=4)

    arrow(ax, (0.287, 0.380), (0.312, 0.780), color=C_BLUE, lw=1.2, rad=-0.05)
    arrow(ax, (0.441, 0.695), (0.441, 0.653), color=C_BLUE, lw=1.05)
    arrow(ax, (0.441, 0.425), (0.441, 0.385), color=C_AMBER, lw=1.0)

    # Column 3: Unified Dual-Level State Feedback
    box(ax, 0.595, 0.21, 0.393, 0.755, "#F0FDFA", C_TEAL, lw=1.2, r=0.018)
    box(ax, 0.605, 0.892, 0.373, 0.062, C_TEAL, C_TEAL, lw=0.6, r=0.012, z=3)
    ax.text(0.7915, 0.923, "3. One Attention Map $\\alpha_{\\mathrm{tok}}$ $\\rightarrow$ Two State Levels", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color="white", zorder=4)

    # Level 1 Box
    box(ax, 0.610, 0.568, 0.363, 0.300, "#FFFFFF", C_TEAL, lw=1.0, r=0.012, z=3)
    ax.text(0.7915, 0.836, "Level 1: Probabilistic Passage Belief $(b_L, b_D)$", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=C_TEAL, zorder=4)
    ax.text(0.7915, 0.774, "Aggregate passage attribution $w_{\\mathrm{attn}}(p_k) \\propto \\sum_{i \\in [s_k, e_k)} \\alpha_{\\mathrm{tok}}(i)$",
            ha="center", va="center", fontsize=5.75, color=C_NAVY, zorder=4)
    box(ax, 0.625, 0.665, 0.333, 0.078, "#CCFBF1", C_TEAL, lw=0.75, r=0.010, z=4)
    ax.text(0.7915, 0.704, "Channel-Preserving Update: $o_m(p) \\propto P_m(p)\\cdot(1 + 2\\,w_{\\mathrm{attn}}(p))$",
            ha="center", va="center", fontsize=5.85, fontweight="bold", color="#115E59", zorder=5)
    ax.text(0.7915, 0.612, "Independent per channel $m\\in\\{L,D\\}$ on $\\mathrm{Top5}(P_m) \\cup \\{w_{\\mathrm{attn}}\\geq 0.25\\}$\nPreserves BM25/BGE diversity ($-5.2$ pp Top-1 disagreement, no collapse)",
            ha="center", va="center", fontsize=5.55, color=C_SLATE, zorder=4)

    # Level 2 Box
    box(ax, 0.610, 0.235, 0.363, 0.308, "#FFFFFF", C_TEAL, lw=1.0, r=0.012, z=3)
    ax.text(0.7915, 0.511, "Level 2: Zero-Decode Native Dual-Space $(\\mathbf{u}_L, \\mathbf{u}_D)$", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color=C_TEAL, zorder=4)
    box(ax, 0.625, 0.376, 0.160, 0.110, "#F8FAFC", "#64748B", lw=0.75, r=0.010, z=4)
    ax.text(0.705, 0.460, "BM25 Sparse $\\mathbf{u}_L$", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_NAVY, zorder=5)
    ax.text(0.705, 0.408, "Top-8 attended excerpt\nwords $\\times$ IDF (0 halluc.)", ha="center", va="center", fontsize=5.4, color=C_SLATE, zorder=5)

    box(ax, 0.798, 0.376, 0.160, 0.110, "#F8FAFC", "#64748B", lw=0.75, r=0.010, z=4)
    ax.text(0.878, 0.460, "BGE Dense $\\mathbf{u}_D$", ha="center", va="center", fontsize=6.0, fontweight="bold", color=C_NAVY, zorder=5)
    ax.text(0.878, 0.408, "Attn.-weighted $\\mathbf{e}(p_k)$ EMA\n(0 extra BGE encodes)", ha="center", va="center", fontsize=5.4, color=C_SLATE, zorder=5)

    ax.text(0.7915, 0.295, "Targets cross-document switches outside $T_m$ neighbor graph\nStrictly gated into fresh $F_m$ only (zero interference with $p_{\\mathrm{switch}}$)",
            ha="center", va="center", fontsize=5.55, color=C_SLATE, zorder=4)

    # Arrows from Hook/Guard to Level 1 & Level 2
    arrow(ax, (0.556, 0.545), (0.610, 0.720), color=C_TEAL, lw=1.2)
    arrow(ax, (0.556, 0.515), (0.610, 0.405), color=C_TEAL, lw=1.2)

    # Bottom Closed-Loop Feedback Bar
    box(ax, 0.012, 0.045, 0.976, 0.115, "#F1F5F9", C_SLATE, lw=0.95, r=0.014, z=2)
    ax.text(0.50, 0.102, "Closed-Loop Turn Transition ($t \\rightarrow t+1$): Updated $(b_L,c_L,\\mathbf{u}_L)$ and $(b_D,c_D,\\mathbf{u}_D)$ feed next-turn BM25 & BGE; delivered $(q_t, a_t)$ appended to $H_{t+1}$.",
            ha="center", va="center", fontsize=6.15, color=C_NAVY, zorder=3)
    arrow(ax, (0.7915, 0.210), (0.7915, 0.160), color=C_TEAL, lw=1.15)
    arrow(ax, (0.1495, 0.160), (0.1495, 0.210), color=C_NAVY, lw=1.15, ls="--")
    arrow(ax, (0.441, 0.160), (0.441, 0.210), color=C_BLUE, lw=1.0, ls="--")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(OUT / "fig_arch.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "fig_arch_preview.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved fig_arch.pdf")


def make_screen_and_gen_figure():
    """Figure 2: (a) Round-1 4-Direction Screening on dev64; (b) dev64 vs Unseen E Generalization."""
    r1 = {(r["arm"], r["stratum"], r["metric"]): r for r in read_tsv(R1 / "summary_all.tsv")}
    d2 = {(r["arm_or_contrast"], r["stratum"], r["metric"]): r for r in read_tsv(R2 / "dev64_summary.tsv")}
    e2 = {(r["arm_or_contrast"], r["stratum"], r["metric"]): r for r in read_tsv(R2 / "E_summary.tsv")}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75))

    # Panel (a): Round-1 Screening (Turn2+ Prior Hit@1, Turn2+ Prior MRR@5, Switch Prior MRR@5)
    ax = axes[0]
    arms = [
        ("arm1_calib_filter", "Arm 1\nPass-1\nCalib."),
        ("arm2_transition_bank", "Arm 2\n1-Tok\nTrans."),
        ("arm3_dual_space_state", "Arm 3\nDistill.\nDual-Sp."),
        ("arm4_attn_window_state", "Arm 4\nAttn.\nWindow"),
    ]
    series = [
        ("Turn2+", "Prior_Hit@1", "T2+ Prior Hit@1", "#1D4ED8"),
        ("Turn2+", "Prior_MRR@5", "T2+ Prior MRR@5", "#0F766E"),
        ("Switch", "Prior_MRR@5", "Switch Prior MRR@5", "#D97706"),
    ]
    x = np.arange(len(arms))
    w = 0.25
    ax.axhline(0, color="#334155", lw=0.85, zorder=2)
    for j, (st, m, lbl, col) in enumerate(series):
        deltas, lo_err, hi_err = [], [], []
        for a, _ in arms:
            row = r1[(a, st, m)]
            d = float(row["delta_pp_vs_arm0"])
            lo = float(row["paired_ci_low_pp"])
            hi = float(row["paired_ci_high_pp"])
            deltas.append(d)
            lo_err.append(max(0.0, d - lo))
            hi_err.append(max(0.0, hi - d))
        pos = x + (j - 1) * w
        ax.bar(pos, deltas, width=w * 0.88, color=col, alpha=0.88, label=lbl, zorder=3)
        ax.errorbar(pos, deltas, yerr=[lo_err, hi_err], fmt="none", ecolor="#1E293B", elinewidth=0.85, capsize=2.0, zorder=4)

    # Annotate the two significant bars cleanly
    ax.annotate("+1.29*", xy=(2 + w, 2.95), xytext=(2 + w, 4.15), ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color="#B45309")
    ax.annotate("+3.21*", xy=(3 - w, 6.05), xytext=(3 - w, 6.55), ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color="#1D4ED8")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=6.6)
    ax.set_ylim(-7.5, 9.6)
    ax.set_ylabel(r"$\Delta$ vs. Blind Baseline (pp, 95% CI)")
    ax.set_title("(a) Round-1 Screening on dev64 (4 Directions)", fontweight="bold", pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.65)
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, handlelength=1.0)

    # Panel (b): Stage-1 dev64 vs Stage-2 Unseen E Generalization (Prior MRR@5 & Prior Recall@12)
    ax = axes[1]
    arms_v2 = [
        ("v2_arm1_prob_only", "Level 1\nOnly"),
        ("v2_arm3_dual_joint", "Dual-Level\nJoint"),
        ("v2_arm4_dual_fast", "Dual-Level\nFast"),
    ]
    groups = [
        ("dev64: Prior MRR@5", d2, "Turn2+", "Prior_MRR@5", "#2563EB"),
        ("Unseen E: Prior MRR@5", e2, "Turn2+", "Prior_MRR@5", "#DC2626"),
        ("Unseen E: Prior Rec@12", e2, "Turn2+", "Prior_Recall@12", "#0D9488"),
    ]
    x2 = np.arange(len(arms_v2))
    w2 = 0.25
    ax.axhline(0, color="#334155", lw=0.85, zorder=2)
    for j, (lbl, src, st, m, col) in enumerate(groups):
        deltas, lo_err, hi_err = [], [], []
        for a, _ in arms_v2:
            row = src[(a, st, m)]
            d = float(row["delta_vs_arm0"])
            lo = float(row["paired_ci_low"])
            hi = float(row["paired_ci_high"])
            deltas.append(d)
            lo_err.append(max(0.0, d - lo))
            hi_err.append(max(0.0, hi - d))
        pos = x2 + (j - 1) * w2
        ax.bar(pos, deltas, width=w2 * 0.88, color=col, alpha=0.88, label=lbl, zorder=3)
        ax.errorbar(pos, deltas, yerr=[lo_err, hi_err], fmt="none", ecolor="#1E293B", elinewidth=0.85, capsize=2.0, zorder=4)

    ax.annotate("+1.73*", xy=(0 - w2, 3.70), xytext=(0 - w2, 4.05), ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color="#1D4ED8")
    ax.annotate("+0.00", xy=(0, 1.15), xytext=(0, 1.55), ha="center", va="bottom",
                fontsize=5.8, color="#B91C1C")
    ax.annotate("+0.32", xy=(1, 1.55), xytext=(1, 1.95), ha="center", va="bottom",
                fontsize=5.8, color="#B91C1C")
    ax.annotate("+1.07", xy=(1 + w2, 2.52), xytext=(1 + w2, 2.90), ha="center", va="bottom",
                fontsize=5.8, color="#0F766E")

    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in arms_v2], fontsize=6.8)
    ax.set_ylim(-2.2, 5.7)
    ax.set_ylabel(r"Turn2+ $\Delta$ vs. Base (pp, 95% CI)")
    ax.set_title("(b) dev64 Gain vs. Frozen Unseen E Confirmation", fontweight="bold", pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.65)
    ax.legend(frameon=False, loc="upper right", fontsize=5.9, handlelength=1.0)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_screen_factorial.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "fig_screen_factorial_preview.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved fig_screen_factorial.pdf")


def make_efficiency_diag_figure():
    """Figure 3: (a) Switch-Gate Isolation & Channel Health; (b) Rerank Token & Hook Overhead Savings."""
    r1_d = {(r["arm"], r["diagnostic"]): float(r["value"]) for r in read_tsv(R1 / "state_diagnostics.tsv")}
    e_s = {(r["arm_or_contrast"], r["stratum"], r["metric"]): r for r in read_tsv(R2 / "E_summary.tsv")}
    e_d = {(r["arm_or_contrast"], r["stratum"], r["metric"]): r for r in read_tsv(R2 / "E_diagnostics.tsv")}
    d_d = {(r["arm_or_contrast"], r["stratum"], r["metric"]): r for r in read_tsv(R2 / "dev64_diagnostics.tsv")}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55))

    # Panel (a): Channel Health & p_switch Isolation (E Turn2+ & Round-1 Bug Contrast)
    ax = axes[0]
    cats = ["Dense $p_{\\mathrm{switch}}$\n(Bug vs. Fixed)", "Top-1 Doc\nDisagr. (%)", "Top-5\nJaccard (%)"]
    # Plot normalized 0-100 scale (dense_p_switch * 100)
    base_vals = [
        float(e_s[("v2_arm0_base", "Turn2+", "dense_p_switch")]["value"]) * 100,
        float(e_s[("v2_arm0_base", "Turn2+", "Top-1_Doc_Disagreement")]["value"]),
        float(e_s[("v2_arm0_base", "Turn2+", "Top-5_Jaccard")]["value"]),
    ]
    r1_bug_vals = [
        r1_d[("arm3_dual_space_state", "dense_p_switch")] * 100,
        r1_d[("arm3_dual_space_state", "top1_doc_disagreement_pct")],
        r1_d[("arm3_dual_space_state", "top5_jaccard")] * 100,
    ]
    joint_vals = [
        float(e_s[("v2_arm3_dual_joint", "Turn2+", "dense_p_switch")]["value"]) * 100,
        float(e_s[("v2_arm3_dual_joint", "Turn2+", "Top-1_Doc_Disagreement")]["value"]),
        float(e_s[("v2_arm3_dual_joint", "Turn2+", "Top-5_Jaccard")]["value"]),
    ]
    x = np.arange(len(cats))
    w = 0.25
    b1 = ax.bar(x - w, base_vals, width=w * 0.88, color="#64748B", label="Base (E T2+)", zorder=3)
    b2 = ax.bar(x, r1_bug_vals, width=w * 0.88, color="#F59E0B", label="R1 Arm 3 (Unisolated)", zorder=3)
    b3 = ax.bar(x + w, joint_vals, width=w * 0.88, color="#0F766E", label="v2 Joint (Isolated, E)", zorder=3)

    for b, v in [(b2[0], r1_bug_vals[0]), (b3[0], joint_vals[0]), (b3[1], joint_vals[1]), (b3[2], joint_vals[2])]:
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom",
                fontsize=5.8, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=6.7)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Percentage / Scaled Prob. (%)")
    ax.set_title("(a) Switch-Gate Isolation & Channel Diversity", fontweight="bold", pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.65)
    ax.legend(frameon=False, loc="upper right", fontsize=5.9, handlelength=1.0)

    # Panel (b): Efficiency Gains (Unpadded Rerank Tokens & Extraction GPU ms)
    ax = axes[1]
    labels = ["dev64\nJoint", "dev64\nFast", "E\nJoint", "E\nFast"]
    toks = [
        float(d_d[("v2_arm3_dual_joint", "All", "rerank_tokens")]["value"]),
        float(d_d[("v2_arm4_dual_fast", "All", "rerank_tokens")]["value"]),
        float(e_d[("v2_arm3_dual_joint", "All", "rerank_tokens")]["value"]),
        float(e_d[("v2_arm4_dual_fast", "All", "rerank_tokens")]["value"]),
    ]
    colors = ["#94A3B8", "#0F766E", "#64748B", "#DC2626"]
    x2 = np.arange(len(labels))
    bars = ax.bar(x2, toks, width=0.52, color=colors, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    for idx_b, (b, v) in enumerate(zip(bars, toks)):
        extra = ""
        if idx_b == 1:
            pct = (toks[1] - toks[0]) / toks[0] * 100
            extra = f"\n({pct:.1f}%)"
        elif idx_b == 3:
            pct = (toks[3] - toks[2]) / toks[2] * 100
            extra = f"\n({pct:.1f}%)"
        ax.text(b.get_x() + b.get_width() / 2, v + 18, f"{v:.0f}{extra}", ha="center", va="bottom",
                fontsize=6.0, fontweight="bold" if idx_b in (1, 3) else "normal",
                color=colors[idx_b] if idx_b in (1, 3) else "#334155")

    # Inset callout for Hook 34x speedup
    ax.text(
        0.50, 0.12,
        "Attention Extraction Cost:\nR1 Post-Hoc Prefill: 137.2 ms\nv2 Decode QK Hook: 3.5 ms (39x faster)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.8),
        color="#78350F", zorder=5,
    )

    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylim(0, 1280)
    ax.set_ylabel("Unpadded Rerank Tokens / Turn")
    ax.set_title("(b) Adaptive Rerank Savings & Hook Speedup", fontweight="bold", pad=5)
    ax.grid(True, axis="y", ls=":", lw=0.5, alpha=0.65)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_efficiency_diagnostics.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "fig_efficiency_diagnostics_preview.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved fig_efficiency_diagnostics.pdf")


def main():
    make_arch_figure()
    make_screen_and_gen_figure()
    make_efficiency_diag_figure()


if __name__ == "__main__":
    main()
