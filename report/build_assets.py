"""Build CVPR tables and a vector figure from the verified experiment summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
METRICS = ROOT.parent / "results" / "reported" / "benchmark"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)


def load(filename):
    return json.loads((METRICS / filename).read_text())


def percent(value):
    return f"{100 * value:.2f}"


def row(*values):
    return " & ".join(str(value) for value in values) + r" \\"


validation = load("validation_summary.json")
held_out = load("structure/test_breakdown.json")
validation_chunks = load("structure/validation_summary.json")
test_chunks = load("structure/test_summary.json")
ablation = load("structure/ablation_summary.json")["groups"]["all"]
timing = load("experiment2/latency_summary.json")
answers = load("held_out/answer_summary.json")

method_names = {
    "current": "Current query",
    "concat": "Full concatenation",
    "rewrite": "Full-history rewrite",
    "recent2": "Fixed recent-2",
    "selective": "Original selective",
    "conditional": "Conditional (ours)",
}

groups = held_out["groups"]
overall = groups["all"]
passages = validation["indexed_passages"]
assert passages == 4608 and validation["all"]["turns"] == 4427
assert held_out["turns"] == overall["turns"] == 4335
assert (validation_chunks["turns"], test_chunks["turns"]) == (4427, 4335)
assert all(s["structure_passages"] == 4110 for s in (validation_chunks, test_chunks))
assert ablation["turns"] == 790 and answers["questions"] == 64
assert overall["methods"]["recent2"]["hit5_count"] == 2515
assert overall["methods"]["conditional"]["hit5_count"] == 2507

data_rows = []
for name, summary in (("Validation", validation), ("Test", held_out)):
    stratified = summary["by_stratum"] if name == "Validation" else summary["groups"]
    data_rows.append(row(name, "661", f'{sum(stratified[k]["turns"] for k in ("first","continued","switched")):,}',
                         *[f'{stratified[k]["turns"]:,}' for k in ("first","continued","switched")]))

retrieval_rows = []
for method, name in method_names.items():
    all_metrics = overall["methods"][method]
    val = validation_chunks["structure"][method]
    cols = [percent(val["hit5"]),
            percent(all_metrics["hit1"]), percent(all_metrics["hit5"]), f'{all_metrics["mrr5"]:.4f}',
            f'{all_metrics["mean_history_tokens"]:.1f}', percent(groups["continued"]["methods"][method]["hit5"]),
            percent(groups["switched"]["methods"][method]["hit5"])]
    if method == "conditional":
        name = r"\textbf{" + name + "}"
    retrieval_rows.append(row(name, *cols))

chunking_rows = []
for method, name in method_names.items():
    values = []
    for split in (validation_chunks, test_chunks):
        values.extend(percent(split[index][method]["hit5"]) for index in ("word", "structure"))
        delta = split["hit5_structure_minus_word"][method]["difference"]
        values.append(f"{100 * delta:+.2f}")
    chunking_rows.append(row(name, *values))

ablation_rows = []
for key, name in (("recent", "Most recent"), ("relevant", "By relevance")):
    long = ablation["methods"][key + "_full"]
    short = ablation["methods"][key + "_sentence"]
    ablation_rows.append(row(name, percent(long["hit5"]), percent(short["hit5"]),
                             f'{long["mean_history_tokens"]:.1f}', f'{short["mean_history_tokens"]:.1f}'))

timing_rows = []
for method in ("recent2", "conditional"):
    spec = timing["methods"][method]
    timing_rows.append(row(method_names[method], *[f'{spec[k]:.1f}' for k in ("mean_ms", "p50_ms", "p95_ms")], spec["rewrite_calls"]))

answer_rows = []
for method in ("current", "recent2", "conditional"):
    a = answers["totals"][method]
    answer_rows.append(row(method_names[method], a["accuracy"]["correct"], a["citation"]["supported"],
                           a["joint_correct_supported"], a["accuracy"]["abstain"]))

for name, data in (("splits", data_rows), ("retrieval", retrieval_rows), ("chunking", chunking_rows),
                   ("ablation", ablation_rows), ("timing", timing_rows), ("answers", answer_rows)):
    (FIGURES / f"{name}_rows.tex").write_text("\n".join(data) + "\n" + r"\bottomrule" + "\n")


plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlepad": 8, "axes.labelcolor": "#283541",
    "xtick.color": "#283541", "ytick.color": "#283541", "axes.edgecolor": "#87939d",
    "axes.labelsize": 8.6, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
})
blue, orange, ink, gray = "#174c75", "#a33b18", "#21313e", "#75868f"
fig, (cost, effect) = plt.subplots(1, 2, figsize=(7.1, 2.45),
                                 gridspec_kw={"width_ratios": [1.08, 1]})
x = [
    0,
    100 * overall["conditional_rewrite_rate"],
    100 * overall["recent2_rewrite_rate"],
]
y = [100 * overall["methods"][m]["hit5"] for m in ("current", "conditional", "recent2")]
for xv, yv, marker, color in zip(x, y, ("s", "D", "o"), (gray, orange, blue)):
    cost.scatter(xv, yv, s=44, marker=marker, color=color, zorder=4)
for xv, yv, name, loc, alignment in zip(x, y, ("Current query", "Conditional", "Fixed recent-2"),
                                        ((7, 4), (-8, -10), (-3, 8)), ("left", "right", "right")):
    cost.annotate(name, (xv, yv), xytext=loc, textcoords="offset points",
                  va="center", ha=alignment, color=ink, fontsize=8.4)
cost.set(xlim=(-5, 94), ylim=(36.2, 61), yticks=[40, 45, 50, 55, 60],
         xlabel="Rewrite calls per 100 turns", ylabel="Hit@5 (%)")
cost.grid(axis="y", color="#dce3e8", linewidth=.65, zorder=0)
cost.set_title("(a) Retrieval quality and rewrite cost", loc="left", fontsize=9.5)

names = ["All turns", "Same document", "Document switch"]
effects = [groups[k]["conditional_minus_recent2_hit5"] for k in ("all", "continued", "switched")]
for i, item in enumerate(effects):
    diff = item["difference"] * 100
    lo, hi = [z * 100 for z in item["ci95"]]
    color = orange if i == 0 else blue
    effect.errorbar(diff, 2-i, xerr=[[diff - lo], [hi - diff]], marker="o", markersize=4.3,
                    color=color, capsize=3, linewidth=1.3, zorder=3)
effect.axvline(-1, color=orange, linewidth=.85, linestyle=(0, (4, 3)), alpha=.75, zorder=1)
effect.axvline(0, color=gray, linewidth=.85, zorder=1)
effect.set(xlim=(-1.6, 3.32), ylim=(-.5, 2.5), yticks=[2, 1, 0], yticklabels=names,
           xticks=[-1, 0, 1, 2, 3], xlabel="Conditional minus fixed recent-2 (pp)")
effect.tick_params(axis="y", length=0)
effect.legend(handles=[Line2D([0], [0], color=orange, linewidth=.85, linestyle=(0, (4, 3)),
                             label="Overall margin")],
              loc="lower right", frameon=False, fontsize=7.4, handlelength=1.7)
effect.set_title("(b) Paired differences in Hit@5", loc="left", fontsize=9.5)
fig.subplots_adjust(left=.083, right=.984, bottom=.218, top=.835, wspace=.50)
fig.savefig(FIGURES / "held_out_tradeoff.pdf", transparent=True)
