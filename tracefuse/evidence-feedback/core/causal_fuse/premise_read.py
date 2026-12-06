"""Recover a stalled conversation by asking the corpus for the rule that applies to the user's premise."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from live_read import run_pass
from online_search import Search
from reader_loop import MODEL
from reader_probe import Probe,candidate_set
from window_index import Windows


PLAN = ("The assistant reported insufficient evidence. Determine what information the reference documents should supply. "
        "Treat the user's stated personal circumstances and explicit hypothetical assumptions as premises. "
        "Public rules or factual claims about the world still require a source. A short yes or no "
        "establishes a specific premise only if the previous exchange identifies it. Return exactly two short lines. "
        "USER: quote a relevant phrase verbatim from a user message, or NONE. "
        "LOOKUP: one standalone search question asking for the rule, consequence or detail needed from documents. "
        "Preserve uncertainty about personal facts the user has not supplied.")
REWRITE = ("The assistant reported insufficient evidence. Write one short standalone search query for evidence that "
           "would help answer the current user. Use the conversation to resolve references. Return only the query.")
ROLE = ("Respond to the current user in at most two sentences. Use the user's stated or hypothetical circumstances "
        "as premises. Use the excerpts for rules, consequences and other external facts. Acknowledge a correction or "
        "confirmation in the conversation. If the excerpts give a conditional answer, explain what applies. "
        "If a necessary personal detail is missing, ask one specific question. If the excerpts do not establish "
        "the needed information, say 'Insufficient evidence'.")
ARMS = ("first","instruction","notes","lookup_standard","lookup_role","rewrite_role")
POLICIES = ("routed","opposite")


def chat(net,system,body):
    return net.tok.apply_chat_template([dict(role="system",content=system),dict(role="user",content=body)],
                                       tokenize=True,add_generation_prompt=True,enable_thinking=False)


def transcript(q,h):
    return "\n".join(["User: "+u+"\nAssistant: "+a for u,a in h[-2:]]+["Current user: "+q])


def plan_query(text,q,h):
    basis=re.search(r"(?im)^\s*USER\s*:\s*(.*)$",text)
    request=re.search(r"(?im)^\s*LOOKUP\s*:\s*(.*)$",text)
    quote=basis.group(1).strip().strip('"“”') if basis else ""
    normal=lambda s:" ".join(s.casefold().split())
    supplied=[normal(u) for u,a in h[-2:]]+[normal(q)]
    valid=bool(quote and normal(quote)!="none" and any(normal(quote) in u for u in supplied))
    lookup=request.group(1).strip().strip('"“”') if request else ""
    return dict(quote=quote if valid else "",lookup=lookup if 1<=len(lookup.split())<=36 else q,
                quote_verified=valid,lookup_parsed=bool(lookup and len(lookup.split())<=36))


def role_answer(net,idx,q,h,r,plan):
    source=[idx.read(j,s,100) for j,s in zip(r["ranking"],r["offsets"])]
    body=transcript(q,h)+"\nExcerpts:\n"+"\n".join(f"[{i+1}] {v}" for i,v in enumerate(source))
    if plan:
        if plan["quote"]:
            body+="\nUser's words: "+plan["quote"]
        body+="\nDocument question: "+plan["lookup"]
    return chat(net,ROLE,body)


def revise(net,idx,search,jobs,first,arms,batch):
    triggered=[j for j,r in enumerate(first) if "insufficient evidence" in r["answer"].casefold()]
    outputs=[{n:r for n in arms} for r in first]
    details={j:dict(plan={},direct="",planner_input=0,planner_output=0,retrieval_inputs=0,
                    retrieval_outputs=0,probe_inputs=0,final_inputs=0,final_outputs=0) for j in triggered}
    def generate(prompts):
        return [result for i in range(0,len(prompts),batch) for result in net.answer(prompts[i:i+batch])]
    plan_modes=[]
    if set(arms)&{"notes","lookup_standard","lookup_role","rewrite_role",*POLICIES}:
        plan_modes.append("plan")
    if "rewrite_role" in arms:
        plan_modes.append("direct")
    tasks=[];prompts=[]
    for j in triggered:
        row=jobs[j]
        text=transcript(row["q"],row["history"])+"\nFirst answer: "+first[j]["answer"]
        for mode in plan_modes:
            tasks.append((j,mode))
            prompts.append(chat(net,PLAN if mode=="plan" else REWRITE,text))
    for (j,mode),p,(ans,toks) in zip(tasks,prompts,generate(prompts)):
        info=details[j]
        info["planner_input"]+=len(p)
        info["planner_output"]+=len(toks)
        if mode=="plan":
            info["plan"]=plan_query(ans,jobs[j]["q"],jobs[j]["history"])
            info["raw_plan"]=ans
        else:
            value=next((s.strip().strip('"') for s in ans.splitlines() if s.strip()),"")
            info["direct"]=value if value and len(value.split())<=36 else jobs[j]["q"]
    sources={};requests=[];tags=[]
    def lookup_needed(j,arm):
        verified=bool(details[j]["plan"].get("quote_verified"))
        return arm in ("lookup_role","lookup_standard") or (arm=="routed" and not verified) or (arm=="opposite" and verified)
    for j in triggered:
        for m,needed in (("lookup",any(lookup_needed(j,arm) for arm in arms)),("direct","rewrite_role" in arms)):
            if needed:
                text=details[j]["plan"]["lookup"] if m=="lookup" else details[j]["direct"]
                requests.append(text);tags.append((j,m))
    if requests:
        channels=search.query_channels(requests)
        views=idx.queries(requests)
        extra=[]
        for (j,mode),text,(lex,dense),view in zip(tags,requests,channels,views):
            row=jobs[j];c=row["candidates"];l,r=row["original"][:2]
            def conditional(v):
                v=v[c].astype(float)
                return v/max(v.sum(),1e-12)
            old=.35*conditional(l)+.65*conditional(r)
            new=.35*conditional(lex)+.65*conditional(dense)
            prior=np.log((.5*old+.5*new).clip(1e-15))
            # All policies retain the same twelve parent candidates. The new question
            # changes the channel scores and the passage region shown to the reader.
            extra.append(dict(row,prior=prior,query=[(view,1.)],mode="target"))
        for start in range(0,len(extra),batch):
            revisions=run_pass(net,idx,extra[start:start+batch],False,batch)
            for (j,m),r in zip(tags[start:start+batch],revisions):
                sources[j,m]=r
                details[j]["retrieval_inputs"]+=r["prompt_tokens"]
                details[j]["retrieval_outputs"]+=r["answer_tokens"]
                details[j]["probe_inputs"]+=r["probe_prompt_tokens"]
                if m=="lookup" and "lookup_standard" in arms:
                    outputs[j]["lookup_standard"]=r
    prompts=[];tags=[];unique={}
    for j in triggered:
        row=jobs[j]
        for arm in arms:
            if arm in ("first","lookup_standard"):
                continue
            r=(sources[j,"lookup"] if lookup_needed(j,arm) else sources[j,"direct"] if arm=="rewrite_role" else first[j])
            plan=details[j]["plan"] if arm!="instruction" else {}
            p=role_answer(net,idx,row["q"],row["history"],r,plan)
            key=tuple(p)
            if key not in unique:
                unique[key]=len(prompts)
                prompts.append(p)
            tags.append((j,arm,r,unique[key]))
    generated=generate(prompts)
    charged=set()
    for j,arm,r,i in tags:
        value,ids=generated[i]
        outputs[j][arm]=dict(r,answer=value,answer_tokens=len(ids),prompt_tokens=len(prompts[i]))
        if (j,i) not in charged:
            details[j]["final_inputs"]+=len(prompts[i]);details[j]["final_outputs"]+=len(ids);charged.add((j,i))
    return outputs,details


def main():
    ap=argparse.ArgumentParser()
    for n in ("data","index","out"):
        ap.add_argument(n,type=Path)
    select=ap.add_mutually_exclusive_group(required=True)
    select.add_argument("--trajectory",type=Path)
    select.add_argument("--live",choices=(*ARMS[1:],*POLICIES))
    ap.add_argument("--batch",type=int,default=8)
    a=ap.parse_args()
    read=lambda f:{tuple(r["key"]):r for r in map(json.loads,f.read_text().splitlines())}
    fixed=read(a.trajectory) if a.trajectory else {}
    turns=json.loads((a.data/"turns.json").read_text())
    ps=json.loads((a.data/"passages.json").read_text())
    if a.trajectory and set(fixed)!={tuple(t["key"]) for t in turns}:
        raise ValueError("Incomplete reference trajectory")
    files=[Path(__file__),Path(__file__).with_name("live_read.py"),a.index/"manifest.json"]
    if a.trajectory:
        files.append(a.trajectory)
    cfg={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    cfg.update(model=MODEL,live=a.live,batch=a.batch)
    marker=a.out.with_suffix(".config.json")
    if marker.exists():
        assert json.loads(marker.read_text())==cfg
    else:
        marker.write_text(json.dumps(cfg))
    x=np.load(a.data/"features.npz")["x"]
    idx=Windows(a.data,a.index)
    search=Search(Path(__file__).resolve().parent,ps,a.data) if a.live not in ("instruction","notes") else None
    net=Probe(MODEL)
    groups=defaultdict(list)
    for i,t in enumerate(turns):
        groups[tuple(t["key"][:2])].append(i)
    groups=list(groups.values())
    done=read(a.out) if a.out.exists() else {}
    start=time.monotonic()
    with a.out.open("a",buffering=1) as out:
        for off in range(0,len(groups),a.batch):
            batch=groups[off:off+a.batch]
            history=[[] for _ in batch]
            for step in range(max(map(len,batch))):
                jobs=[];children=[]
                for j,g in enumerate(batch):
                    if step>=len(g):
                        continue
                    i=g[step];t=turns[i];k=tuple(t["key"]);q=t["question"]
                    if k in done:
                        history[j].append((q,fixed[k]["answer"] if a.trajectory else done[k]["answer"]))
                        continue
                    c=candidate_set(x[i])
                    prior=np.log((.35*x[i,0,c]+.65*x[i,1,c]).clip(1e-15))
                    jobs.append(dict(key=k,q=q,history=history[j],original=x[i],candidates=c,prior=prior,
                                     query=[(idx.queries([q])[0],1.)],seen={},mode="target",rank_view="answers",exclude=set()))
                    children.append(j)
                if not jobs:
                    continue
                first=[fixed[r["key"]]["stages"][0] for r in jobs] if a.trajectory else run_pass(net,idx,jobs,True,a.batch)
                modes=(*ARMS,*POLICIES) if a.trajectory else (a.live,)
                output,details=revise(net,idx,search,jobs,first,modes,a.batch)
                for n,(j,row,res,r) in enumerate(zip(children,jobs,output,first)):
                    info=details.get(n,{})
                    if a.trajectory:
                        record=dict(key=row["key"],arms=res,decision=info)
                        previous=r["answer"]
                    else:
                        final=res[a.live]
                        record=dict(key=row["key"],**final,decision=info,stages=[r,final] if info else [r])
                        record["probe_prompt_tokens"]=r["probe_prompt_tokens"]+info.get("probe_inputs",0)
                        record["prompt_tokens"]=r["prompt_tokens"]+sum(info.get(i,0) for i in ("planner_input","retrieval_inputs","final_inputs"))
                        record["answer_tokens"]=r["answer_tokens"]+sum(info.get(i,0) for i in ("planner_output","retrieval_outputs","final_outputs"))
                        previous=final["answer"]
                    out.write(json.dumps(record)+"\n")
                    history[j].append((row["q"],previous))
            print(min(off+len(batch),len(groups)),len(groups),round(time.monotonic()-start),flush=True)


if __name__=="__main__":main()
