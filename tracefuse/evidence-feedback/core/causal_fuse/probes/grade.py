"""Pair by turn and resample whole dialogues, preserving their varying lengths."""
import csv,json,re,string
import hashlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
R=D.parents[1]
def lines(p):return [json.loads(s) for s in p.read_bytes().splitlines()]
def idx(rows):return {tuple(r["key"]):r for r in rows}
def f1(s,t):
    def tok(x):return Counter(re.sub(r"\b(a|an|the)\b"," ",x.lower().translate(str.maketrans("","",string.punctuation))).split())
    a,b=tok(s),tok(t);n=sum(a.values())+sum(b.values())
    return 2*sum((a&b).values())/n if n else 1.
def refuse(x):return int("insufficient evidence" in x.casefold())
def retrieval(rank,g):
    where=next((i+1 for i,p in enumerate(rank[:5]) if p in g),0)
    return int(where==1),int(where>0),1/where if where else 0
def grade():
    for manifest in ("freeze.sha256","a_matched.sha256"):
        for line in (D/manifest).read_text().splitlines():
            digest,file=line.split(maxsplit=1)
            assert hashlib.sha256((D/file).read_bytes()).hexdigest()==digest,file
    data=defaultdict(list)
    def add(p,s,g,m,unit,base,new):data[p,s,g,m].append((unit,base,new))
    qa={r["id"]:r for r in json.loads((D/"a_input.json").read_bytes())}
    label_path=R/"cache/mtragun/labels.json"
    if not label_path.exists():label_path=D.parent/"mtragun_labels.json"
    gold={r["id"]:r for r in json.loads(label_path.read_bytes())}
    scores=lines(D/"A.jsonl")
    assert len(scores)==507 and {r["id"] for r in scores}==qa.keys()==gold.keys()
    for r in scores:
        k=r["id"];g=gold[k];a=qa[k];changed=r["accepted"]
        assert r["answer"]==(a["second"] if changed else a["first"]) and a["base"]==(a["second"] if a["retry"] else a["first"])
        for label in ["All",g["answerability"]]:
            for m,x,y in [("F1",f1(a["base"],g["answer"]),f1(r["answer"],g["answer"])),("refusal",refuse(a["base"]),refuse(r["answer"])),("reread",int(a["retry"]),int(changed))]:
                add("A","MTRAG-UN",label,m,k,x,y)
    for ver in ("original","2507"):
        matched=lines(D/f"A_matched_{ver}.jsonl")
        assert len(matched)==507 and {r["id"] for r in matched}==gold.keys()
        for r in matched:
            k=r["id"];g=gold[k]
            assert r["accepted"]==(r["retry"] and r["lift"]>0)
            if ver=="original":assert r["base"]==qa[k]["base"]
            for group in ("All",g["answerability"]):
                for m,b,y in [("F1",f1(r["base"],g["answer"]),f1(r["answer"],g["answer"])),("refusal",refuse(r["base"]),refuse(r["answer"])),("reread",int(r["retry"]),int(r["accepted"]))]:
                    add("A","matched-"+ver,group,m,k,b,y)
    exposure=[]
    for split in ["dev","E"]:
        refs=idx(lines(D.parent/f"{split}_ranks.jsonl"))
        bl=idx(lines(D/f"blind_{split}.jsonl"));loo=idx(lines(D/f"loo_{split}.jsonl"))
        assert bl.keys()==refs.keys()==loo.keys() and len(bl)==(444 if split=="dev" else 679)
        for arm in [bl,loo]:
            histories=defaultdict(list)
            for k in sorted(arm):
                h=histories[k[:2]];x=arm[k]
                assert x["turn"]==len(h)+1 and [list(pair) for pair in h[-2:]]==x["history"]
                h.append((refs[k]["question"],x["answer"]))
        for k,g in refs.items():
            x=bl[k];y=loo[k];gold=g["gold"]
            assert x["pool"]==g["hist"] and set(x["original"])==set(x["mixed"])==set(g["hist"])
            h,raw,z=(np.array(x[f]) for f in ("hist_prior","raw_prior","z"))
            q=np.exp(z-z.max());q/=q.sum()
            eta=float(q@(h/(h+raw)))
            assert abs(eta-x["eta"])<2e-6
            for field,prior in [("original",h),("mixed",x["eta"]*h+(1-x["eta"])*raw)]:
                order=np.argsort(-(np.log(prior.clip(1e-30))+.25*z),kind="stable")
                assert [x["pool"][i] for i in order]==x[field]
            ll=np.asarray(y["ll"]); drop=(ll[0]-ll[2:]).clip(min=0)
            assert y["updated"]==bool(ll[0]>ll[1] and drop.sum()>0)
            assert np.allclose(y["weight"],drop/drop.sum() if y["updated"] else np.zeros(5))
            assert abs(sum(y["weight"])-int(y["updated"]))<1e-8
            if x["turn"]==1:assert x["pool"]==y["pool"]
            if not gold:continue
            for p,base,new,groups in [("B",x["original"],x["mixed"],["All",g["stratum"]]),("C",x["ranking"],y["ranking"],["All"]+(["Turn2+"] if y["turn"]>1 else [])+(["Turn4+"] if y["turn"]>3 else []))]:
                for label in groups:
                    for m,u,v in zip(["Hit@1","Hit@5","MRR@5"],retrieval(base,gold),retrieval(new,gold)):
                        add(p,split,label,m,k[:2],u,v)
            if y["turn"]>1:
                inside=[i for i,pid in enumerate(y["ranking"]) if pid in gold]
                mass=sum(y["weight"][i] for i in inside)
                rr=np.array([1/j for j in range(1,6)]);rr/=rr.sum()
                for label in ["Turn2+"]+(["Gold-in-five"] if inside else [])+(["Gold-in-five-and-update"] if inside and y["updated"] else []):
                    for m,base in [("gold mass vs uniform",len(inside)/5),("gold mass vs reciprocal rank",sum(rr[i] for i in inside))]:
                        add("C",split,label,m,k[:2],base,mass)
        exposure.append(dict(split=split,turns=len(loo),written=sum(r["updated"] for r in loo.values()),different_pools=sum(bl[k]["pool"]!=loo[k]["pool"] for k in loo),first5_different=sum(bl[k]["ranking"]!=loo[k]["ranking"] for k in loo)))
    result=[]
    for (p,s,g,m),v in data.items():
        units=sorted({x[0] for x in v}); ix={u:i for i,u in enumerate(units)}
        agg=np.zeros((len(units),3))
        for u,b,n in v:agg[ix[u]]+=[1,b,n]
        rng=np.random.default_rng(3565)
        res=[]
        for batch in range(20):
            draw=rng.multinomial(len(units),np.full(len(units),1/len(units)),size=500)
            totals=draw@agg
            res.extend((totals[:,2]-totals[:,1])/totals[:,0])
        low,high=np.quantile(res,[.025,.975])*100
        _,b,n=agg.sum(0)/len(v)*100
        result.append(dict(probe=p,split=s,group=g,metric=m,turns=len(v),units=len(units),baseline=b,probe_value=n,delta=n-b,low=low,high=high))
    def emit(name,rows):
        with (D/name).open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=rows[0],delimiter="\t");w.writeheader();w.writerows(rows)
    emit("summary.tsv",result);emit("feedback.tsv",exposure)
    tab={(r["probe"],r["split"],r["group"],r["metric"]):r for r in result}
    a=tab["A","MTRAG-UN","UNANSWERABLE","F1"]["delta"]>=3.5 and tab["A","MTRAG-UN","ANSWERABLE","F1"]["delta"]>=-.5 and tab["A","MTRAG-UN","UNANSWERABLE","refusal"]["low"]>0
    ms=["Hit@1","Hit@5","MRR@5"]
    b=all(tab["B","E","Switch",m]["low"]>0 and tab["B","E","Same",m]["delta"]>=0 for m in ms)
    c=all(tab["C","E","Turn2+",m]["delta"]>0 for m in ms) and all(tab["C","E","Turn2+",m]["low"]>0 for m in ["gold mass vs uniform","gold mass vs reciprocal rank"])
    decisions=dict(A=bool(a),B=bool(b),C=bool(c))
    for ver in ("original","2507"):
        s="matched-"+ver
        decisions["A_"+ver]=bool(tab["A",s,"UNANSWERABLE","F1"]["delta"]>=3.5 and tab["A",s,"ANSWERABLE","F1"]["delta"]>=-.5 and tab["A",s,"UNANSWERABLE","refusal"]["low"]>0)
    (D/"decision.json").write_text(json.dumps(decisions),encoding="utf8")
if __name__=="__main__":grade()
