"""Run isolated probes against frozen public inputs without reference annotations."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse,json,sys,time,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
import numpy as np
import torch
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R),str(D/"retriever"),str(D/"retriever/tracefuse")]
from reader_probe import Probe
from premise_read import ROLE,chat,transcript
MODEL=R/"bpef_v1/verified_model"
def load(n):return json.loads((D/n).read_bytes())
def lines(p):return [json.loads(l) for l in p.read_bytes().splitlines()] if p.exists() else []
def write(f,r):
    f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n");f.flush()
def normalized(a):
    a=np.asarray(a,dtype=float);return a/a.sum()
def soft(v):return normalized(np.exp(v-np.max(v)))
def gate_mass(z,h,r):
    q=soft(z)
    return float(q@(h/(h+r)))
def reread_prompt(net,q,h,ex):
    return chat(net,ROLE,transcript(q,h)+"\nExcerpts:\n"+"\n".join(f"[{j+1}] {s}" for j,s in enumerate(ex)))

@torch.inference_mode()
def score(net,prompts,answer_ids):
    if not answer_ids:return [0.]*len(prompts)
    seqs=[p+answer_ids for p in prompts]
    ids,mask=net.batch(seqs)
    pos=(mask.cumsum(1)-1).clamp_min(0)
    hid=net.net.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
    tokens=torch.tensor(answer_ids,device="cuda")
    # Suffix -m-1 predicts the first answer token; each row is left padded.
    hid=hid[:,-len(answer_ids)-1:-1]
    pieces=[]
    for i in range(0,len(tokens),12):
        logits=net.net.lm_head(hid[:,i:i+12]).float()
        target=tokens[i:i+12][None,:,None].expand(len(prompts),-1,1)
        pieces.append(logits.gather(-1,target).squeeze(-1)-logits.logsumexp(-1))
    return torch.cat(pieces,1).mean(1).tolist()

def run_a(net):
    path=D/"A.jsonl"; seen={r["id"] for r in lines(path)}
    with path.open("a",encoding="utf8") as f:
        for r in load("a_input.json"):
            if r["id"] in seen:continue
            q,h,ex=r["q"],r["h"],r["ex"]
            ids=net.tok.encode(r["second"],add_special_tokens=False)
            full,empty=score(net,[reread_prompt(net,q,h,x) for x in [ex,[]]],ids)
            lift=full-empty
            write(f,dict(id=r["id"],tokens=len(ids),full=full,empty=empty,lift=lift,retry=r["retry"],accepted=r["retry"] and lift>0,answer=r["second"] if r["retry"] and lift>0 else r["first"]))

def natural(net,arm,batch):
    from multidoc_eval import BM25,tokens
    from history_bm25.model import ScaleIndex,BCARScale
    from dense_model import DenseIndex,DenseV42,DenseConfig
    from replay_hybrid import Scores,text_key
    from window_index import Windows
    p=load("passages.json");qs=load("queries.json"); vec=np.load(D/"vectors.npz")
    index=ScaleIndex(BM25(p));dense=DenseIndex(index,Scores(vec["p"],vec["v"],[text_key(q) for q in qs]))
    cfg=DenseConfig(beta_cos=28.,theta0=-4.,w_out=36.,w_in=5.,rho=.97)
    profile=load("retriever/history_bm25/profiles.json")["retrieved"]
    win=Windows(R/"official_source",R/"md_windows")
    qvec=dict(zip(qs,vec["v"]))
    @lru_cache(maxsize=40000)
    def loc(q,pid):return win.choose(pid,[((Counter(tokens(q)),qvec[q]),1.)])
    for split,flat in load("panels.json").items():
        path=D/f"{arm}_{split}.jsonl";done={tuple(r["key"]):r for r in lines(path)}
        groups=defaultdict(list)
        for row in flat:groups[tuple(row["key"][:2])].append(row)
        episodes=list(groups.values())
        with path.open("a",encoding="utf8") as f:
            for start in range(0,len(episodes),batch):
                streams=episodes[start:start+batch]
                models=[(BCARScale.from_profile(index,profile),DenseV42(dense,cfg)) for _ in streams]
                histories=[[] for _ in streams]
                for turn in range(max(map(len,streams))):
                    jobs=[];active=[]
                    for i,stream in enumerate(streams):
                        if turn>=len(stream):continue
                        r=stream[turn];key=tuple(r["key"]);q=r["question"];h=histories[i]
                        lex,sem=models[i];a,b=lex.retrieve(q),sem.retrieve(q)
                        prior=.35*a.probability+.65*b.probability
                        pool=np.argsort(-prior,kind="stable")[:12].tolist()
                        if arm=="blind" and pool!=r["hist"]:raise ValueError(f"rank mismatch {key} {pool} {r['hist']}")
                        active.append((i,r,a,b,pool))
                        if key in done:continue
                        ev=[win.read(pid,loc(q,pid),100) for pid in pool[:5]]
                        jobs.append((i,r,prior,pool,ev,h))
                    if jobs:
                        out=net.answer([net.prompt(r["question"],h,ev) for i,r,pr,p,ev,h in jobs])
                        if arm=="blind":
                            prompts=[]
                            for i,r,pr,p,ev,h in jobs:
                                previews=[win.read(pid,loc(r["question"],pid),55) for pid in p]
                                for view in [previews,previews[6:]+previews[:6]]:prompts.append(net.select_prompt(r["question"],h,view,[]))
                            zz=np.concatenate([net.logits(prompts[t:t+4]) for t in range(0,len(prompts),4)])
                        for j,((i,r,pr,p,ev,h),(ans,ids)) in enumerate(zip(jobs,out)):
                            key=tuple(r["key"]);q=r["question"]
                            row=dict(key=key,turn=turn+1,pool=p,ranking=p[:5],answer=ans,history=h[-2:],tokens=len(ids),offsets=[loc(q,pid) for pid in p[:5]])
                            if arm=="blind":
                                z=(zz[2*j]+np.roll(zz[2*j+1],6))/2
                                hist,raw=normalized(pr[p]),normalized(r["raw"])
                                eta=gate_mass(z,hist,raw)
                                def rank(x):return [p[t] for t in np.argsort(-(np.log(x.clip(1e-30))+.25*z),kind="stable")]
                                row.update(z=z.tolist(),hist_prior=hist.tolist(),raw_prior=raw.tolist(),eta=eta,original=rank(hist),mixed=rank(eta*hist+(1-eta)*raw))
                            else:
                                # Keep original excerpt numbers stable when masking one passage.
                                prompts=[net.prompt(q,h,ev),net.prompt(q,h,[])]
                                for t in range(5):
                                    masked=list(ev);masked[t]=""
                                    prompts.append(net.prompt(q,h,masked))
                                ll=score(net,prompts,ids)
                                lift=ll[0]-ll[1];w=np.maximum(0,ll[0]-np.asarray(ll[2:]))
                                updated=bool(lift>0 and w.sum()>0)
                                row.update(ll=ll,lift=lift,weight=(normalized(w) if updated else np.zeros(5)).tolist(),updated=updated)
                            write(f,row);done[key]=row
                    for i,r,a,b,p in active:
                        row=done[tuple(r["key"])];assert row["pool"]==p
                        lex,sem=models[i]
                        if arm=="blind":
                            lex.observe_retrieved(a,profile["source"]);sem.observe_retrieved(b,b.rank())
                        elif row["updated"]:
                            w=np.zeros_like(a.probability);w[p[:5]]=row["weight"]
                            lex._update(a,w,a.g_raw);sem.update(b,w)
                        histories[i].append((r["question"],row["answer"]))
                print(arm,split,min(start+batch,len(streams)),len(streams),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=["A","blind","loo"]);parser.add_argument("--batch",type=int,default=6)
    args=parser.parse_args()
    assert (MODEL/"VERIFIED").exists()
    net=Probe(str(MODEL))
    if args.mode=="A":run_a(net)
    else:natural(net,args.mode,args.batch)
