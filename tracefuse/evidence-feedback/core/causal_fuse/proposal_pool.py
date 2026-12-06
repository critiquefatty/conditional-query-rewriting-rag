"""Build a matched 12-passage pool and measure whether generator proposals extend lexical/dense recall."""
import argparse,json
from pathlib import Path
import numpy as np


def base_pool(features):
    l,r=features[:2]
    prior=.35*l+.65*r
    order=np.argsort(-prior,kind="stable")
    ids=list(order[:6])
    for ch in (l,r):
        for k in np.argsort(-ch,kind="stable")[:5]:
            if k not in ids:ids.append(k)
    for k in order:
        if len(ids)>=12:break
        if k not in ids:ids.append(k)
    return sorted(ids[:12],key=lambda k:-prior[k]),order


def make_pool(features,proposal,kind,slots=4):
    base,all_ids=base_pool(features)
    if kind=="base" or (kind in ("excess","raw_change") and proposal["mass"]<1e-7):return np.array(base)
    # Eight ordinary candidates are protected; every experimental condition has 12 slots total.
    result=base[:12-slots]
    offers=all_ids if kind=="deeper_hybrid" else proposal["proposals"][kind]
    for k in offers:
        if k not in result:result.append(int(k))
        if len(result)==12:break
    assert len(set(result))==12
    prior=.35*features[0]+.65*features[1]
    return np.array(sorted(result,key=lambda k:-prior[k]))


def main():
    p=argparse.ArgumentParser()
    for name in ("data","proposals","out"):p.add_argument(name,type=Path)
    p.add_argument("--labels",type=Path)
    args=p.parse_args()
    x=np.load(args.data/"features.npz")["x"]
    rs={tuple(r["key"]):r for r in map(json.loads,args.proposals.read_text().splitlines())}
    labs=json.loads((args.labels or args.data/"grade.json").read_text())
    assert {tuple(r["key"]) for r in labs}==set(rs)
    results={};names=("base","deeper_hybrid","current","questions","answers","excess","raw_change")
    for i,r in enumerate(labs):
        if not r["gold"]:continue
        row=rs[tuple(r["key"])]
        for name in names:
            pool=make_pool(x[i],row,name)
            hit=bool(set(r["gold"])&set(pool))
            first=next((j for j,k in enumerate(pool,1) if k in r["gold"]),0)
            results.setdefault(name,[]).append((hit,first))
    output={}
    base=np.array(results["base"])[:,0]
    for name,values in results.items():
        arr=np.asarray(values);hit,rank=arr.T
        output[name]=dict(n=len(hit),pool_recall=float(hit.mean()),rescued=int((hit>base).sum()),lost=int((hit<base).sum()),
                          prior_hit5=float(((rank>0)&(rank<=5)).mean()),per_turn=arr.tolist())
        print(name,round(100*hit.mean(),2),output[name]["rescued"],output[name]["lost"])
    args.out.write_text(json.dumps(output))
if __name__=="__main__":main()
