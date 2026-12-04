"""Draw the publication-size vector schematic for the Method section."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 520, 178
INK, LINE = "#182932", "#52646b"
LEX, DENSE = "#25605d", "#36546e"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
})


def main():
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")

    def panel(left, top, right, bottom, fill, edge):
        ax.add_patch(FancyBboxPatch(
            (left, top), right - left, bottom - top,
            boxstyle="round,pad=0,rounding_size=3", linewidth=0.85,
            facecolor=fill, edgecolor=edge, zorder=2,
        ))

    def label(x, y, content, size=8.5, weight="normal", color=INK):
        ax.text(x, y, content, ha="center", va="center", fontsize=size,
                color=color, fontweight=weight, zorder=3)

    def line(*points):
        x, y = zip(*points)
        ax.plot(x, y, lw=0.9, color=LINE, solid_capstyle="round", zorder=1)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.9,
            shrinkA=0, shrinkB=0.7, color=LINE, zorder=1,
        ))

    def fork(x, y):
        ax.plot(x, y, "o", color=LINE, markersize=2.5, zorder=1)

    panel(194, 1, 326, 19, "#f6f8f8", LINE)
    label(260, 10, r"Current question  $q_t$", 9.5, "semibold")
    line((260, 19), (260, 24))
    line((130, 24), (391, 24))
    fork(260, 24)
    for center in (130, 391):
        arrow((center, 24), (center, 31))

    panel(6, 31, 254, 76, "#edf6f2", LEX)
    label(130, 41, "BM25   |   Lexical retrieval", 10, "semibold", LEX)
    label(130, 54, "Weight exact term matches in titles and passages.")
    label(130, 66, r"Blend fresh search with lexical history $(b_L,c_L)$.")
    panel(267, 31, 515, 76, "#eef3f8", DENSE)
    label(391, 41, "BGE   |   Dense retrieval", 10, "semibold", DENSE)
    label(391, 54, "Compare query and passage embeddings by cosine.")
    label(391, 66, r"Blend fresh search with dense history $(b_D,c_D)$.")

    line((130, 76), (130, 83), (391, 83), (391, 76))
    fork(260, 83)
    arrow((260, 83), (260, 89))
    panel(135, 89, 385, 108, "white", LINE)
    label(260, 98.5, r"Channel passage distributions  $P_L$, $P_D$", 9)
    line((260, 108), (260, 116))
    line((130, 116), (391, 116))
    fork(260, 116)
    for center in (130, 391):
        arrow((center, 116), (center, 124))

    panel(6, 124, 254, 172, "#f1f4f4", LINE)
    label(130, 135, "Fuse for the final ranking", 9.5, "semibold")
    label(130, 148, "Fuse the two passage distributions.")
    label(130, 160, "Return the five highest-ranked passages.")

    panel(267, 124, 515, 172, "#f1f4f4", LINE)
    label(391, 135, "Update each channel for the next turn", 9.5, "semibold")
    label(391, 148, "Use its own rankings or score the completed answer.")
    label(391, 160, r"Carry the updated state $(b'_m,c'_m)$.")

    fig.savefig(ROOT / "method_flow.pdf", metadata={
        "Title": "One turn of TraceFuse",
        "Creator": "Matplotlib",
    })
    fig.savefig(ROOT / "method_flow.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
