"""Closed-loop RAG. Each dialogue can only see its questions, generated answers and corpus."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = ("Answer the current question using the excerpts below. Use the conversation to resolve "
          "references. Give a concise factual answer of at most two sentences. If the excerpts "
          "do not support an answer, say 'Insufficient evidence'.")
MODEL=os.environ.get("TRACEFUSE_READER","/arrayb/liuhuayi/RAG/runtime/Qwen3-4B")

def normalize(v):
    return v/max(float(v.sum()),1e-30)

def softmax(v):
    return normalize(np.exp(v-v.max()))

def retrieve(x, doc, memory):
    l,r,lex,dense=x
    base=.35*l+.65*r
    if not memory:
        return np.argsort(-base,kind="stable")[:5]
    posterior=np.zeros(len(doc),dtype=float)
    for lag,(rank,credit) in enumerate(reversed(memory[-3:])):
        np.add.at(posterior,rank,credit*(.5**lag))
    docmass=np.bincount(doc,weights=posterior,minlength=doc.max()+1)
    if not docmass.any():
        return np.argsort(-base,kind="stable")[:5]
    # Read in the remembered source using *this* question. A source competes with
    # corpus search according to its best lexical and semantic question matches.
    proposal=np.zeros_like(posterior)
    for d in np.flatnonzero(docmass):
        idx=np.flatnonzero(doc==d)
        local=.5*softmax(1.4*lex[idx])+.5*softmax(28*dense[idx])
        support=.5*np.exp(1.4*(lex[idx].max()-lex.max()))+.5*np.exp(28*(dense[idx].max()-dense.max()))
        proposal[idx]=docmass[d]*math.sqrt(support)*local
    return np.argsort(-(base+.8*proposal),kind="stable")[:5]

class Reader:
    def __init__(self,model):
        self.tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
        self.tok.padding_side="left"
        self.net=AutoModelForCausalLM.from_pretrained(model,torch_dtype=torch.bfloat16,local_files_only=True,
                                                       attn_implementation="sdpa").to("cuda").eval()
        self.pad=self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def prompt(self,q,history,excerpts):
        past="\n".join("User: "+a+"\nAssistant: "+b for a,b in history[-2:])
        evidence="\n".join("[{}] {}".format(i+1,p) for i,p in enumerate(excerpts)) or "(no excerpts)"
        msg=[dict(role="system",content=SYSTEM),dict(role="user",content="Conversation:\n"+past+"\nExcerpts:\n"+evidence+"\nCurrent question: "+q)]
        return self.tok.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,enable_thinking=False)

    def batch(self,seqs):
        width=max(map(len,seqs))
        toks=torch.full((len(seqs),width),self.pad,device="cuda")
        mask=torch.zeros_like(toks)
        for i,seq in enumerate(seqs):
            toks[i,-len(seq):]=torch.as_tensor(seq,device="cuda")
            mask[i,-len(seq):]=1
        return toks,mask

    @torch.inference_mode()
    def answer(self,prompts):
        toks,mask=self.batch(prompts)
        out=self.net.generate(toks,attention_mask=mask,do_sample=False,max_new_tokens=80,pad_token_id=self.pad)
        result=[]
        for ids in out[:,toks.shape[1]:].tolist():
            for j,token in enumerate(ids):
                if token in self.tok.all_special_ids:
                    ids=ids[:j]
                    break
            result.append((self.tok.decode(ids,skip_special_tokens=True).strip(),ids))
        return result

    @torch.inference_mode()
    def credit(self,q,history,excerpts,answer,ids):
        if not ids or "insufficient evidence" in answer.lower():
            return [0.]*len(excerpts)
        # Score the same generated tokens on an empty context and on each singleton.
        # They all use the same source ordinal [1]. The evidence text is the intervention.
        prompts=[self.prompt(q,history,[])]+[self.prompt(q,history,[ex]) for ex in excerpts]
        toks,mask=self.batch([p+ids for p in prompts])
        pos=(mask.cumsum(1)-1).clamp_min(0)
        hidden=self.net.model(input_ids=toks,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
        logits=self.net.lm_head(hidden[:,-len(ids)-1:-1,:]).float()
        targets=torch.tensor(ids,device="cuda").view(1,-1,1).expand(len(prompts),-1,-1)
        logp=(logits.gather(2,targets).squeeze(2)-logits.logsumexp(2)).cpu().numpy()
        gain=np.maximum(0, logp[1:]-logp[:1])
        strength=1-np.exp(-gain)
        # Credit for a particular token is shared among excerpts that explain it.
        # Token surprise under the empty context weights content above boilerplate.
        surprise=np.minimum(8,-logp[0])
        weight=surprise/max(surprise.sum(),1e-9)
        result=((strength/strength.sum(0).clip(1e-9))*strength.max(0)*weight).sum(1)
        return result.tolist()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--mode",choices=("base","uniform","overlap","attribution"),required=True)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--limit",type=int,default=0)
    args=p.parse_args()
    raw=np.load(args.data/"features.npz")
    x,doc=raw["x"],raw["doc"]
    turns=json.loads((args.data/"turns.json").read_text())
    passages=json.loads((args.data/"passages.json").read_text())
    episodes=defaultdict(list)
    for i,t in enumerate(turns):
        episodes[tuple(t["key"][:2])].append(i)
    episodes=list(episodes.values())
    if args.limit: episodes=episodes[:args.limit]
    reader=Reader(args.model)
    metadata=dict(mode=args.mode,model=args.model,script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  features=hashlib.sha256((args.data/"features.npz").read_bytes()).hexdigest(),limit=args.limit,batch=args.batch)
    config=args.out.with_suffix(".config.json")
    if config.exists(): assert metadata==json.loads(config.read_text())
    else: config.write_text(json.dumps(metadata))
    done={}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            row=json.loads(line)
            done[tuple(row["key"])]=row
    excerpt=[(p["title"]+" | "+" ".join(p["text"].split()[:100])) for p in passages]
    started=time.monotonic()
    with args.out.open("a",encoding="utf-8",buffering=1) as output:
        for start in range(0,len(episodes),args.batch):
            batch=episodes[start:start+args.batch]
            histories=[[] for _ in batch]
            memories=[[] for _ in batch]
            for step in range(max(map(len,batch))):
                jobs=[]
                for j,stream in enumerate(batch):
                    if step>=len(stream): continue
                    i=stream[step]; key=tuple(turns[i]["key"]); q=turns[i]["question"]
                    if key in done:
                        row=done[key]
                        histories[j].append((q,row["answer"]))
                        if args.mode!="base": memories[j].append((row["ranking"],np.array(row["credit"])))
                        continue
                    ranking=retrieve(x[i],doc,memories[j])
                    ex=[excerpt[k] for k in ranking]
                    jobs.append((j,key,q,ranking,ex,reader.prompt(q,histories[j],ex)))
                if not jobs: continue
                generated=reader.answer([job[-1] for job in jobs])
                for (j,key,q,ranking,ex,prompt),(answer,ids) in zip(jobs,generated):
                    if args.mode=="attribution":
                        credit=reader.credit(q,histories[j],ex,answer,ids)
                    elif args.mode=="overlap":
                        words=set(re.findall(r"\w+",answer.lower()))
                        mass=np.array([len(words & set(re.findall(r"\w+",t.lower()))) for t in ex],dtype=float)
                        credit=normalize(mass).tolist() if "insufficient evidence" not in answer.lower() else [0.]*5
                    else: credit=[.2]*5
                    row=dict(key=key,answer=answer,ranking=ranking.tolist(),credit=credit,
                             prompt_tokens=len(prompt),answer_tokens=len(ids))
                    output.write(json.dumps(row)+"\n")
                    histories[j].append((q,answer))
                    if args.mode!="base": memories[j].append((ranking,np.array(credit)))
            print(args.mode,"dialogues",min(start+args.batch,len(episodes)),"/",len(episodes),"seconds",round(time.monotonic()-started),flush=True)
if __name__=="__main__": main()
