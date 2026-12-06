"""Test whether a failed answer should reduce belief in a passage or only in the text already read."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from window_index import Windows


def reading_interval(start,length):
    s=min(max(0,start-22),max(0,length-100))
    return s,min(s+100,length)


def location_views(idx,pid,question,old,old_user,need,placeholder,seen):
    ids=idx.at[pid]
    starts=idx.offsets[ids,1].astype(int)
    length=len(idx.words[pid])
    intervals=[reading_interval(s,length) for s in starts]
    # Negative feedback concerns only the word range that was available to the reader.
    fresh=np.array([1-max((max(0,min(end,b)-max(start,a))/max(1,end-start) for a,b in seen),default=0.) for start,end in intervals])
    get=lambda q:idx.distribution(pid,[(q,1.)])
    cur=get(question)
    def residual(source):
        prior=get(source)
        return cur*(2*cur/np.maximum(cur+prior,1e-12))
    def choose(scores):return int(starts[np.argmax(scores)])
    if fresh.max()>0:
        scores=cur*fresh
        equal=fresh
        guided=(.5*cur+.5*get(need))*fresh
    else:scores=cur;equal=np.ones(len(cur));guided=.5*cur+.5*get(need)
    options=dict(current=choose(cur),new_current=choose(scores),most_unread=choose(equal),new_need=choose(guided),
                 residual_answer=choose(residual(old)),residual_question=choose(residual(old_user)),residual_unrelated=choose(residual(placeholder)))
    return options


def main():
    p=argparse.ArgumentParser()
    for k in ("data","index","trajectory","probe","original_views","out"):p.add_argument(k,type=Path)
    p.add_argument("--actions",type=Path)
    args=p.parse_args()
    idx=Windows(args.data,args.index);ts=json.loads((args.data/"turns.json").read_text());features=np.load(args.data/"features.npz")["x"]
    read=lambda fp:{tuple(r["key"]):r for r in map(json.loads,fp.read_text().splitlines())}
    base,probe,views=map(read,(args.trajectory,args.probe,args.original_views));actions={}
    if args.actions:
        for r in map(json.loads,args.actions.read_text().splitlines()):
            if r["kind"]=="contrast":actions.setdefault(tuple(r["key"]),r["query"])
    done=read(args.out) if args.out.exists() else {}
    check={fp.name:hashlib.sha256(fp.read_bytes()).hexdigest() for fp in (Path(__file__),args.trajectory,args.probe,args.original_views)}
    marker=args.out.with_suffix(".config.json")
    if marker.exists():assert json.loads(marker.read_text())==check
    else:marker.write_text(json.dumps(check))
    candidates_by_domain={}
    for t in ts:
        k=tuple(t["key"]);a=base[k]["answer"]
        if a.strip() and "insufficient evidence" not in a.casefold():candidates_by_domain.setdefault(k[0],[]).append((k,a))
    h=[];past=None;last_ids=[];t0=time.monotonic()
    with args.out.open("a",buffering=1) as out:
        for i,t in enumerate(ts):
            k=tuple(t["key"]);q=t["question"]
            if past!=k[:2]:h=[];last_ids=[];past=k[:2]
            if k not in done:
                pr,v=probe[k],views[k];cand=np.asarray(pr["candidates"]);assert list(cand)==v["candidates"]
                original=np.log((.35*features[i,0,cand]+.65*features[i,1,cand]).clip(1e-15))+.25*np.asarray(pr["arms"]["answers"])
                top=set(cand[np.argsort(-original,kind="stable")[:5]].tolist())
                oldq,old=h[-1] if h else ("","");refusal="insufficient evidence" in old.casefold()
                unrelated=[(j,a) for j,a in candidates_by_domain[k[0]] if j[:2]!=k[:2]]
                other=min(unrelated,key=lambda pair:(abs(len(pair[1].split())-len(old.split())),str(pair[0])))[1] if h and unrelated else q
                texts=[q,old if h and not refusal else q,oldq or q,actions.get(k,q),other]
                encoded=idx.queries(texts)
                all_views={n:list(starts) for n,starts in v["views"].items()}
                modes=("new_current","most_unread","new_need","residual_answer","residual_question","residual_unrelated","prior_refusal","always_avoid_previous","leave_prefix_current")
                all_views.update({n:[] for n in modes})
                for j,pid in enumerate(cand):
                    current=location_views(idx,pid,*encoded,[(0,100)] if pid in top else [])
                    for n in modes[:6]:all_views[n].append(current[n])
                    avoid=location_views(idx,pid,*encoded,[(0,100)])["new_current"] if pid in last_ids and pid not in top else current["new_current"]
                    all_views["prior_refusal"].append(avoid if refusal and pid in last_ids else v["views"]["current"][j])
                    all_views["always_avoid_previous"].append(avoid if pid in last_ids else v["views"]["current"][j])
                    all_views["leave_prefix_current"].append(current["new_current"] if pid in top else current["current"])
                out.write(json.dumps(dict(key=k,candidates=v["candidates"],views=all_views))+"\n")
            h.append((q,base[k]["answer"]));last_ids=base[k]["ranking"]
            if (i+1)%100==0:print(i+1,len(ts),round(time.monotonic()-t0),flush=True)


if __name__=="__main__":main()

