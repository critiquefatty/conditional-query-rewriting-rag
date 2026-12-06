"""Matched route and history removals on the frozen BM25/BGE scores."""
import numpy as np


def fresh(score,beta):
    active=np.argsort(-score,kind="stable")[:200]
    logits=beta*score[active].astype(np.float64)
    prob=np.exp(logits-logits.max());prob/=prob.sum()
    result=np.zeros(len(score),dtype=np.float32);result[active]=prob
    return result


def channel_view(x,lexical,dense):
    if lexical==dense=="off":raise ValueError("At least one retrieval route is required.")
    if lexical==dense=="state":return x
    l=fresh(x[2],1.4) if lexical=="fresh" else x[0]
    r=fresh(x[3],28.) if dense=="fresh" else x[1]
    if lexical=="off":l=r
    if dense=="off":r=l
    return np.stack((l,r,x[2],x[3]))
