"""Index equal-length views inside each retrieved passage while preserving original passage IDs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np


def file_digest(stream, algorithm):
    digest = hashlib.new(algorithm)
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest


def limits(length,width,stride):
    if length<=width:return [0]
    starts=list(range(0,length-width+1,stride))
    if starts[-1]!=length-width:starts.append(length-width)
    return starts


def encoder(root,threads):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = file_digest
    sys.path.insert(0, str(root.parent))
    from bge_encoder import Encoder,PREFIX,REVISION
    return Encoder(root/"bge_small",threads=threads),PREFIX,REVISION


def token_function():
    retriever = Path(__file__).resolve().parent / "independent_probes_v1/retriever"
    sys.path.insert(0, str(retriever))
    from multidoc_eval import tokens
    return tokens


def prepare(data,out,threads,restricted=False):
    ps=json.loads((data/"passages.json").read_text())
    root=Path(__file__).resolve().parent;enc,_,rev=encoder(root,threads)
    chosen=range(len(ps))
    if restricted:
        from proposal_pool import base_pool
        x=np.load(data/"features.npz")["x"]
        chosen=sorted({int(k) for row in x for k in base_pool(row)[0]})
        del x
    info=dict(corpus=hashlib.sha256((data/"passages.json").read_bytes()).hexdigest(),encoder=rev,width=55,stride=28,reading=100,
              selected=hashlib.sha256(np.array(chosen,dtype=np.int64).tobytes()).hexdigest(),selected_n=len(chosen))
    out.mkdir(parents=True,exist_ok=True)
    marker=out/"manifest.json"
    if marker.exists():assert json.loads(marker.read_text())==info
    else:marker.write_text(json.dumps(info))
    if (out/"vectors.npy").is_file():return
    offsets=[];texts=[]
    for k in chosen:
        words=ps[k]["text"].split()
        for s in limits(len(words),55,28):
            offsets.append((k,s))
            texts.append(ps[k]["title"]+"\n"+" ".join(words[s:s+55]))
    array=out/"offsets.npy"
    np.save(array,np.asarray(offsets,dtype=np.int32))
    blocks=[];t0=time.monotonic()
    for off in range(0,len(texts),1024):
        path=out/f"block_{off:08d}.npy"
        if path.exists():v=np.load(path)
        else:
            v,_=enc.encode(texts[off:off+1024],256,32)
            with path.with_suffix(".partial").open("wb") as f:np.save(f,v)
            path.with_suffix(".partial").replace(path)
        assert v.shape==(min(1024,len(texts)-off),384)
        blocks.append(v);print(off+len(v),len(texts),round(time.monotonic()-t0),flush=True)
    with (out/"vectors.partial").open("wb") as f:np.save(f,np.concatenate(blocks))
    (out/"vectors.partial").replace(out/"vectors.npy")


class Windows:
    def __init__(self,data,folder,threads=2):
        root=Path(__file__).resolve().parent;self.encoder,self.prefix,_=encoder(root,threads)
        assert json.loads((folder/"manifest.json").read_text())["corpus"]==hashlib.sha256((data/"passages.json").read_bytes()).hexdigest()
        self.ps=json.loads((data/"passages.json").read_text());self.words=[r["text"].split() for r in self.ps]
        self.offsets=np.load(folder/"offsets.npy");self.vectors=np.load(folder/"vectors.npy",mmap_mode="r")
        assert len(self.vectors)==len(self.offsets)
        self.tokens=token_function();self.tf=[];self.at={}
        stats=Counter()
        for r in self.ps:stats.update(set(self.tokens(r["title"]+" "+r["text"])))
        n=len(self.ps)
        self.idf={t:np.log1p((n-f+.5)/(f+.5)) for t,f in stats.items()}
        lengths=[]
        for i,(k,start) in enumerate(self.offsets):
            k=int(k);s=int(start)
            self.at.setdefault(k,[]).append(i)
            terms=self.tokens(" ".join(self.words[k][s:s+55]))
            self.tf.append(Counter(terms));lengths.append(len(terms))
        self.lengths=np.array(lengths);self.avg=max(1,float(self.lengths.mean()))
        if len(self.at)<len(self.ps):
            total=count=0
            for words in self.words:
                for start in limits(len(words),55,28):
                    total+=len(self.tokens(" ".join(words[start:start+55])));count+=1
            self.avg=max(1,total/max(count,1))
        self.cache={}

    def queries(self,texts):
        new=list(dict.fromkeys(t for t in texts if t not in self.cache))
        if new:
            vec,_=self.encoder.encode([self.prefix+t for t in new],256,16)
            for t,v in zip(new,vec):self.cache[t]=(Counter(self.tokens(t)),v)
        return [self.cache[t] for t in texts]

    def read(self,pid,start,width):
        # The long reading view contains the whole short selection window.
        s=start if width==55 else min(max(0,start-(width-55)//2),max(0,len(self.words[pid])-width))
        return self.ps[pid]["title"]+" | "+" ".join(self.words[pid][s:s+width])

    def distribution(self,pid,searches):
        ids=self.at[pid]
        if len(ids)==1:return np.ones(1)
        weights=np.zeros(len(ids))
        for (words,vec),weight in searches:
            dense=28*(self.vectors[ids]@vec)
            sparse=np.zeros(len(ids))
            for j,ix in enumerate(ids):
                tf=self.tf[ix];length=1.2*(.25+.75*self.lengths[ix]/self.avg)
                for t,count in words.items():
                    f=tf.get(t,0)
                    if f:sparse[j]+=self.idf[t]*(1+np.log(count))*2.2*f/(f+length)
            def soft(v):
                z=np.exp(v-v.max());return z/z.sum()
            weights+=weight*.5*(soft(sparse)+soft(dense))
        return weights

    def choose(self,pid,searches):
        weights=self.distribution(pid,searches)
        return int(self.offsets[self.at[pid][int(weights.argmax())],1])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--restricted",action="store_true")
    args=p.parse_args();prepare(args.data,args.out,args.threads,args.restricted)
