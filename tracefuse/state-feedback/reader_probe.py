"""Listwise reader probes on fixed RAG trajectories; compare question, history, and competing answers."""
import argparse
import json
import hashlib
from pathlib import Path
import time, re
import numpy as np
import torch
from reader_loop import Reader, MODEL

LETTERS="ABCDEFGHIJKL"
RERANK="""You are locating evidence for a conversational answer. Which excerpt most directly supports an accurate answer to the current question? Use the subject and constraints in the conversation. Choose one excerpt letter. Output just the letter."""

def candidate_set(x,alpha=.65):
    l,r,_,_=x
    base=(1-alpha)*l+alpha*r
    b=np.argsort(-base,kind="stable")
    items=list(b[:6])
    for p in (l,r):
        for i in np.argsort(-p,kind="stable")[:5]:
            if i not in items: items.append(i)
    for i in b:
        if len(items)>=12: break
        if i not in items: items.append(i)
    return np.array(sorted(items[:12],key=lambda i:-base[i]))

class Probe(Reader):
    def __init__(self,model):
        super().__init__(model)
        self.letters=[]
        for l in LETTERS:
            ids=self.tok.encode(l,add_special_tokens=False)
            assert len(ids)==1,ids
            self.letters.append(ids[0])
    def select_prompt(self,q,h,items,drafts):
        snippets="\n".join(f"{LETTERS[i]}. {ex}" for i,ex in enumerate(items))
        sections=[]
        if h:
            sections.append("Conversation:\n"+"\n".join("User: "+old+("\nAssistant: "+ans if ans else "") for old,ans in h[-2:]))
        sections.append("Current question: "+q)
        if drafts: sections.append("Two possible answers from different search results are listed below. They may both be wrong. Prefer evidence that establishes which answer applies.\n"+"\n".join(drafts))
        sections.append("Excerpts:\n"+snippets)
        msg=[dict(role="system",content=RERANK),dict(role="user",content="\n\n".join(sections))]
        return self.tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,enable_thinking=False)

    @torch.inference_mode()
    def logits(self,prompts):
        toks,mask=self.batch(prompts)
        pos=(mask.cumsum(1)-1).clamp_min(0)
        out=self.net(input_ids=toks,attention_mask=mask,position_ids=pos,logits_to_keep=1,use_cache=False)
        return out.logits[:,-1,self.letters].float().cpu().numpy()

def probe_scores(probe,q,h,x,passages,candidates,drafts):
    contexts=[passages[i] for i in candidates]
    offsets=(0,len(candidates)//2)
    prompts=[probe.select_prompt(q,h,contexts[o:]+contexts[:o],drafts) for o in offsets]
    scores=probe.logits(prompts)
    return np.mean([np.roll(scores[i],off) for i,off in enumerate(offsets)],axis=0)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("trajectory",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--arms",nargs="+",default=["current","queries","answers","drafts"])
    p.add_argument("--limit",type=int,default=0)
    args=p.parse_args()
    raw=np.load(args.data/"features.npz")
    scores,doc=raw["x"],raw["doc"]
    turns=json.loads((args.data/"turns.json").read_text())
    ps=json.loads((args.data/"passages.json").read_text())
    texts=[p["title"]+" | "+" ".join(p["text"].split()[:55]) for p in ps]
    answers={tuple(r["key"]):r["answer"] for r in map(json.loads,args.trajectory.read_text().splitlines())}
    if set(answers)!={tuple(t["key"]) for t in turns}: raise ValueError("incomplete trajectory")
    done=set()
    conf=args.out.with_suffix(".config.json")
    meta={k:str(v) for k,v in vars(args).items()}
    meta["code"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if conf.exists(): assert json.loads(conf.read_text())==meta
    else: conf.write_text(json.dumps(meta))
    if args.out.exists(): done={tuple(json.loads(l)["key"]) for l in args.out.read_text().splitlines()}
    probe=Probe(args.model)
    shuffled={}
    if "placebo" in args.arms:
        # Diagnostic only. Match response length within the same collection domain,
        # using a different dialogue without consulting either turn's annotations.
        for key,answer in answers.items():
            choices=[(abs(len(a.split())-len(answer.split())),str(k),a) for k,a in answers.items()
                     if k[0]==key[0] and k[:2]!=key[:2] and a!=answer]
            shuffled[key]=min(choices)[2]
    h=[];placebo=[]; previous=None;seen=0
    start=time.monotonic()
    with args.out.open("a",buffering=1) as output:
        for i,t in enumerate(turns):
            k=tuple(t["key"]);q=t["question"]
            if k[:2]!=previous:
                h=[];placebo=[];previous=k[:2];seen+=1
                if args.limit and seen>args.limit: break
            if k not in done:
                x=scores[i];cand=candidate_set(x)
                row=dict(key=k,candidates=cand.tolist(),arms={})
                memo={}
                for arm in args.arms:
                    hist=placebo if arm=="placebo" else h if arm in ("answers","drafts") else [(a,"") for a,b in h] if arm=="queries" else []
                    drafts=[]
                    if arm=="drafts" and h and doc[np.argmax(x[0])]!=doc[np.argmax(x[1])]:
                        contexts=[[texts[idx] for idx in np.argsort(-ch,kind="stable")[:3]] for ch in x[:2]]
                        drafts=[ans for ans,_ in probe.answer([probe.prompt(q,h,c) for c in contexts])]
                    lookup=(tuple(hist[-2:]),tuple(drafts))
                    if lookup not in memo: memo[lookup]=probe_scores(probe,q,hist,x,texts,cand,drafts).tolist()
                    row["arms"][arm]=memo[lookup]
                    if drafts: row["drafts"]=drafts
                output.write(json.dumps(row)+"\n")
            h.append((q,answers[k]))
            if shuffled:placebo.append((q,shuffled[k]))
            if (i+1)%80==0:print(i+1,round(time.monotonic()-start),flush=True)
if __name__=="__main__": main()
