"""Closed-loop conversational RAG that can reopen unread text when its first answer lacks evidence."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from channel_views import channel_view
from reader_loop import MODEL
from reader_probe import Probe,candidate_set
from window_index import Windows
from window_feedback import reading_interval


def choose(index,pid,query,seen,action,seed):
    ids=index.at[pid];starts=index.offsets[ids,1].astype(int)
    if action=="prefix":return 0
    relevance=index.distribution(pid,query)
    if not seen or action=="target":return int(starts[np.argmax(relevance)])
    length=len(index.words[pid]);intervals=[reading_interval(s,length) for s in starts]
    novelty=np.array([1-max(max(0,min(t,b)-max(s,a))/max(1,t-s) for a,b in seen) for s,t in intervals])
    if not novelty.any():return int(starts[np.argmax(relevance)])
    if action=="random":
        # Match availability of genuinely new text; choose without consulting the question.
        eligible=np.flatnonzero(novelty>=novelty.max()*.5)
        return int(starts[eligible[seed%len(eligible)]])
    if action=="unread":return int(starts[np.argmax(relevance*novelty)])
    raise ValueError(action)


def rank_pass(net,idx,jobs):
    prompts=[];views=[];priors=[]
    for row in jobs:
        c=row["candidates"];q=row["q"];h=row["history"];mode=row["mode"]
        v=[]
        for k in c:
            seed=int.from_bytes(hashlib.sha256((repr(row["key"])+"/"+str(k)).encode()).digest()[:4],"big")
            v.append(choose(idx,int(k),row["query"],row["seen"].get(int(k),[]),mode,seed))
        snippets=[idx.read(int(k),s,55) for k,s in zip(c,v)]
        cut=len(c)//2
        rank_history=h if row["rank_view"]=="answers" else [(u,"") for u,a in h] if row["rank_view"]=="queries" else []
        prompts.extend((net.select_prompt(q,rank_history,snippets,[]),net.select_prompt(q,rank_history,snippets[cut:]+snippets[:cut],[])))
        views.append(v);priors.append(row["prior"])
    logits=np.concatenate([net.logits(prompts[i:i+4]) for i in range(0,len(prompts),4)])
    final=[]
    for j,row in enumerate(jobs):
        c=row["candidates"];score=priors[j]+.125*(logits[2*j]+np.roll(logits[2*j+1],len(c)//2))
        order=np.argsort(-score,kind="stable")
        if row["exclude"]:
            order=np.array([i for i in order if int(c[i]) not in row["exclude"]],dtype=int)
        order=order[:5];rank=c[order].tolist();offset=[views[j][k] for k in order]
        final.append(dict(ranking=rank,offsets=offset,probe_prompt_tokens=len(prompts[2*j])+len(prompts[2*j+1])))
    return final


def decode_pass(net,idx,jobs,final,batchsize):
    tokenized=[]
    for row,result in zip(jobs,final):
        excerpts=[idx.read(k,s,100) for k,s in zip(result["ranking"],result["offsets"])]
        msg=net.prompt(row["q"],row["history"],excerpts)
        tokenized.append(msg)
        result["prompt_tokens"]=len(msg)
    answers=[]
    for i in range(0,len(tokenized),batchsize):answers.extend(net.answer(tokenized[i:i+batchsize]))
    for row,(text,tokens) in zip(final,answers):
        row.update(answer=text,answer_tokens=len(tokens))
    return final


def run_pass(net,idx,jobs,prefix,batchsize):
    return decode_pass(net,idx,jobs,rank_pass(net,idx,jobs),batchsize)


def main():
    p=argparse.ArgumentParser()
    for k in ("data","index","out"):p.add_argument(k,type=Path)
    p.add_argument("--first",choices=("prefix","current","questions","answers"),default="current")
    p.add_argument("--retry",choices=("none","repeat","target","unread","random","outside"),default="unread")
    p.add_argument("--rank-view",choices=("answers","queries","current"),default="answers")
    p.add_argument("--reading-channel",choices=("both","lexical","dense"),default="both")
    p.add_argument("--carry",action="store_true",help="On a subsequent turn, revisit another window of previously unhelpful passages.")
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--dense-weight",type=float,default=.65)
    p.add_argument("--lexical",choices=("state","fresh","off"),default="state")
    p.add_argument("--dense",choices=("state","fresh","off"),default="state")
    args=p.parse_args()
    idx=Windows(args.data,args.index);net=Probe(MODEL)
    turns=json.loads((args.data/"turns.json").read_text());x=np.load(args.data/"features.npz")["x"]
    groups=defaultdict(list)
    for i,t in enumerate(turns):groups[tuple(t["key"][:2])].append(i)
    groups=list(groups.values())
    meta={k:str(v) for k,v in vars(args).items()};meta["model"]=MODEL
    for fp in (Path(__file__),Path(__file__).with_name("window_index.py"),args.index/"manifest.json"):
        meta[fp.name]=hashlib.sha256(fp.read_bytes()).hexdigest()
    marker=args.out.with_suffix(".config.json")
    if marker.exists():assert json.loads(marker.read_text())==meta
    else:marker.write_text(json.dumps(meta))
    done={} if not args.out.exists() else {tuple(r["key"]):r for r in map(json.loads,args.out.read_text().splitlines())}
    start=time.monotonic()
    def intervals(stages):
        memory=defaultdict(list)
        for stage in stages:
            for k,anchor in zip(stage["ranking"],stage["offsets"]):memory[k].append(reading_interval(anchor,len(idx.words[k])))
        return dict(memory)
    with args.out.open("a",buffering=1) as out:
        for off in range(0,len(groups),args.batch):
            batch=groups[off:off+args.batch];h=[[] for _ in batch];past=[{} for _ in batch]
            for t in range(max(map(len,batch))):
                jobs=[];children=[]
                for j,stream in enumerate(batch):
                    if t>=len(stream):continue
                    i=stream[t];key=tuple(turns[i]["key"]);q=turns[i]["question"]
                    if key in done:
                        r=done[key];h[j].append((q,r["answer"]));past[j]=intervals(r["stages"]) if r["refused"] else {};continue
                    x0=channel_view(x[i],args.lexical,args.dense);c=candidate_set(x0,args.dense_weight)
                    prior=np.log(((1-args.dense_weight)*x0[0,c]+args.dense_weight*x0[1,c]).clip(1e-15))
                    extra=""
                    if args.first=="questions":extra=" ".join(u for u,a in h[j][-2:])
                    if args.first=="answers":extra=" ".join(u+" "+a for u,a in h[j][-2:])
                    queries=idx.queries([q,q+" "+extra]) if extra else idx.queries([q])
                    if args.reading_channel=="lexical":
                        queries=[(words,np.zeros_like(vector)) for words,vector in queries]
                    elif args.reading_channel=="dense":
                        queries=[(Counter(),vector) for _,vector in queries]
                    seen=past[j] if args.carry else {}
                    mode="unread" if seen else "prefix" if args.first=="prefix" else "target"
                    jobs.append(dict(key=key,q=q,history=h[j],candidates=c,prior=prior,query=[(a,1/len(queries)) for a in queries],
                        seen=seen,mode=mode,rank_view=args.rank_view,exclude=set()))
                    children.append(j)
                if not jobs:continue
                first=run_pass(net,idx,jobs,True,args.batch);stages=[[v] for v in first]
                queued=[];ids=[]
                for n,(row,r) in enumerate(zip(jobs,first)):
                    if args.retry=="none" or "insufficient evidence" not in r["answer"].casefold():continue
                    again=dict(row)
                    if args.retry!="repeat":
                        again["seen"]=intervals([r])
                        again["mode"]=args.retry if args.retry in ("unread","random") else "target"
                        if args.retry=="outside":again["exclude"]=set(r["ranking"])
                    queued.append(again);ids.append(n)
                if queued:
                    for n,res in zip(ids,run_pass(net,idx,queued,False,args.batch)):stages[n].append(res)
                for j,row,st in zip(children,jobs,stages):
                    final=st[-1];refused="insufficient evidence" in final["answer"].casefold()
                    record=dict(key=row["key"],ranking=final["ranking"],answer=final["answer"],offsets=final["offsets"],
                        refused=refused,stages=st,answer_tokens=sum(s["answer_tokens"] for s in st),
                        prompt_tokens=sum(s["prompt_tokens"] for s in st),probe_prompt_tokens=sum(s["probe_prompt_tokens"] for s in st))
                    out.write(json.dumps(record)+"\n");h[j].append((row["q"],final["answer"]));past[j]=intervals(st) if refused else {}
            print(args.first,args.retry,min(off+len(batch),len(groups)),len(groups),round(time.monotonic()-start),flush=True)


if __name__=="__main__":main()

