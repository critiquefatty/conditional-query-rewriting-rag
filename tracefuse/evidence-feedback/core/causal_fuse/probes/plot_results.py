"""Paired changes on the three mechanism-specific primary panels."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
def plot():
    with (D/"summary.tsv").open(encoding="utf8") as f:
        by={(r["probe"],r["split"],r["group"],r["metric"]):r for r in csv.DictReader(f,delimiter="\t")}
    fig,axes=plt.subplots(1,3,figsize=(13,3.6))
    keys=[
        [(("A","matched-"+v,g,"F1"),g.title()+" / "+("original" if v=="original" else "2507")) for v in ("original","2507") for g in ("UNANSWERABLE","ANSWERABLE")],
        [(("B","E",g,m),g+" / "+m) for g in ("Switch","Same") for m in ("Hit@1","Hit@5","MRR@5")],
        [(("C","E","Turn2+",m),m.replace("gold mass vs ","Gold mass vs. ")) for m in ("Hit@1","Hit@5","MRR@5","gold mass vs uniform","gold mass vs reciprocal rank")]]
    for ax,entries,title in zip(axes,keys,["A  Reread adoption","B  Fixed-pool reranking","C  Rolling feedback"]):
        for i,(k,label) in enumerate(entries):
            r=by[k];d,lo,hi=map(float,[r["delta"],r["low"],r["high"]])
            ax.plot([lo,hi],[i,i],color="#4b6689",linewidth=1.6)
            ax.scatter(d,i,color="#275873",s=32,zorder=2)
        ax.axvline(0,color="#656565",linestyle="--",linewidth=.8)
        ax.set_yticks(range(len(entries)),[label for _,label in entries],fontsize=8)
        ax.invert_yaxis();ax.set_title(title,loc="left",fontsize=12)
        ax.set_xlabel("Paired change (pp)")
        ax.spines[["right","top","left"]].set_visible(False)
    fig.suptitle("Qwen probes  |  point estimates and dialogue-bootstrap 95% intervals",fontsize=13)
    fig.tight_layout(pad=1.4)
    fig.savefig(D/"paired_changes.png",dpi=175,bbox_inches="tight")
    plt.close(fig)
if __name__=="__main__":plot()
