import json,zipfile,sys,os
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(R/'bpef_v1'))
import prepare_e as e
import numpy as np
def read(p):return [json.loads(v) for v in p.read_bytes().splitlines()]
def save(name,x): (D/name).write_text(json.dumps(x,ensure_ascii=False),encoding='utf8')
def main():
    mt=R/'cache/mtragun'
    pub={r['id']:r for r in json.loads((mt/'public.json').read_bytes())}
    rows=[]
    for f in sorted(mt.glob('*_answers.jsonl')):
        for r in read(f):
            k=r['id']; a=r['arms']; p=pub[k]
            assert a['direct']['excerpts']==a['targeted']['excerpts']
            rows.append(dict(id=k,q=p['question'],h=p['history'][-2:],ex=a['targeted']['excerpts'],first=a['targeted']['answer'],second=a['direct']['answer'],retry=a['feedback']['retried'],base=a['feedback']['answer']))
    assert len(rows)==len({r['id'] for r in rows})==507
    save('a_input.json',rows)
    panels={}
    for split in ['dev','E']:
        panels[split]=[dict(key=r['key'],question=r['question'],hist=r['hist']) for r in read(D.parent/f'{split}_ranks.jsonl')]
    qs=list(dict.fromkeys(r['question'] for g in panels.values() for r in g))
    with zipfile.ZipFile(e.REPO/'.runtime/multidoc/multidoc2dial.zip') as z:docs=json.load(z.open('multidoc2dial/multidoc2dial_doc.json'))['doc_data']
    ps=[p for domain,group in docs.items() for doc in group.values() for p in e.structure_passages(domain,doc)]
    corpus=json.loads((R/'bpef_v1/inputs/passages.json').read_bytes())
    assert len(ps)==4110 and all(v['text']==p['text'] for v,p in zip(corpus,ps))
    os.environ['TRACEFUSE_BGE_SMALL']=str(e.REPO/'v4_dense/model_bge_small')
    engine=e.Search(R,corpus,e.REPO/'v4_dense/cache')
    vec,_=engine.encoder.encode([engine.prefix+q for q in qs],256,16)
    scores=dict(zip(qs,engine.query_channels(qs)))
    for g in panels.values():
        for r in g:
            l,s=scores[r['question']];r['raw']=(.35*l+.65*s)[r['hist']].tolist()
    save('panels.json',panels);save('queries.json',qs);save('passages.json',ps)
    np.savez_compressed(D/'vectors.npz',v=vec,p=engine.emb)
    with zipfile.ZipFile(D/'inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in ['a_input.json','panels.json','queries.json','passages.json','vectors.npz']:z.write(D/n,n)
        for n in ['multidoc_eval.py','demo.py','rag_core.py','history_bm25/model.py','history_bm25/profiles.json','tracefuse/dense_model.py','tracefuse/replay_hybrid.py']:
            z.write(e.PAPER/n,'retriever/'+n)
if __name__=='__main__':main()
