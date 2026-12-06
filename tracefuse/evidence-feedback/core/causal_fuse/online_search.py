"""Hybrid passage search for free-text queries from the reader, using the frozen corpus index."""
from pathlib import Path
import hashlib,math
from collections import Counter
import numpy as np
from research_paths import retrieval_paths,small_encoder

def file_digest(stream,algo):
    digest=hashlib.new(algo)
    for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
    return digest

class Search:
    def __init__(self,root,passages,data=None):
        if not hasattr(hashlib,"file_digest"): hashlib.file_digest=file_digest
        retrieval_paths()
        from multidoc_eval import BM25,tokens
        from bge_encoder import Encoder,PREFIX
        self.tokens=tokens
        raw=BM25(passages)
        self.n=len(passages);self.idf=raw.idf
        self.post={}
        for term,posting in raw.inverted.items():
            ids=np.array([i for i,f in posting])
            values=np.array([2.2*f/(f+raw.normalizers[i]) for i,f in posting])
            self.post[term]=ids,values
        self.encoder=Encoder(small_encoder(root),threads=3)
        self.prefix=PREFIX
        source=data/"passages_bge_small.npy" if data is not None and (data/"passages_bge_small.npy").is_file() else root/"passages_bge_small.npy"
        self.emb=np.load(source,mmap_mode="r")
        if len(self.emb)!=self.n:
            raise ValueError(f"No matching passage encoding for this {self.n}-passage collection")
    def query_channels(self,texts):
        vec,_=self.encoder.encode([self.prefix+s for s in texts],256,16)
        cos=vec@self.emb.T
        output=[]
        for i,t in enumerate(texts):
            sparse=np.zeros(self.n);weights=[]
            for word,f in Counter(self.tokens(t)).items():
                if word not in self.post:continue
                w=self.idf[word]*(1+math.log(f));idx,v=self.post[word]
                sparse[idx]+=w*v;weights.append(w)
            scale=np.linalg.norm(weights)/sum(weights) if weights else 1.
            def likelihood(v):
                e=np.exp(v-v.max());return e/e.sum()
            output.append((likelihood(1.4*scale*sparse),likelihood(28*cos[i])))
        return output

    def query(self,texts):
        return [.5*l+.5*r for l,r in self.query_channels(texts)]
