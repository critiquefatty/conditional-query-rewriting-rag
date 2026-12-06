"""Checkpoint-matched controls for archived and newly generated answer pairs."""
import argparse
from run_probes import D,Probe,MODEL,load,lines,write,reread_prompt,score
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument("pair",choices=["original","2507"]);args=p.parse_args()
    archive=args.pair=="original"
    model=Path("/arrayb/liuhuayi/RAG/runtime/Qwen3-4B") if archive else MODEL
    net=Probe(str(model))
    path=D/f"A_matched_{args.pair}.jsonl"
    done={r["id"] for r in lines(path)}
    pending=[r for r in load("a_input.json") if r["id"] not in done]
    with path.open("a",encoding="utf8") as f:
        for s in range(0,len(pending),8):
            batch=pending[s:s+8]
            if not archive:
                def generate(fn):return net.answer([fn(net,r["q"],r["h"],r["ex"]) for r in batch])
                first=generate(lambda n,q,h,ex:n.prompt(q,h,ex))
                second=generate(reread_prompt)
            for j,r in enumerate(batch):
                q,h,ex=r["q"],r["h"],r["ex"]
                if archive:
                    a,b=r["first"],r["second"];ids=net.tok.encode(b,add_special_tokens=False)
                else:
                    a=first[j][0];b,ids=second[j]
                retry="insufficient evidence" in a.casefold()
                ll=[None,None];lift=None
                if retry:
                    ll=score(net,[reread_prompt(net,q,h,x) for x in (ex,[])],ids)
                    lift=ll[0]-ll[1]
                use=retry and lift>0
                write(f,dict(id=r["id"],first=a,second=b,tokens=len(ids),retry=retry,full=ll[0],empty=ll[1],lift=lift,accepted=use,base=b if retry else a,answer=b if use else a))
if __name__=="__main__":main()
