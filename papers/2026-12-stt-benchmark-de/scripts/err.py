"""Error analysis over raven.eval committed predictions (public references).
Uses flow.raven's strict-de normalizer (same lens as the DB wer_strict column)."""
import collections
import difflib
import glob
import json
import os
import sys

HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','tables')  # inputs and outputs live in ../tables
R0=os.environ.get('RAVEN_EVAL',os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0,R0)
import jiwer

from raven_eval_core.wer import (
    normalize_strict_de,  # identical to flow.raven api/scripts/lib/wer_metrics.py
)

R=R0+'/artifacts'
SUBS={'avemio-german-mixed-test':'avemio-german-mixed-test','fleurs':'fleurs-de','mls-de':'mls-german','voxpopuli-de':'voxpopuli-de'}
NUMW=('null','eins','zwei','drei','vier','fünf','sechs','sieben','acht','neun','zehn','elf','zwölf','zig','hundert','tausend','million','milliard','ein','zwanzig','dreißig','dreissig')
def isnum(w):
    return any(k in w for k in ('zig','hundert','tausend','million','milliard','zehn','zwölf','dreissig')) or w in ('null','eins','zwei','drei','vier','fünf','sechs','sieben','acht','neun','elf')
def analyse(pairs, freq=None):
    st=collections.Counter()
    for ref,hyp in pairs:
        r=normalize_strict_de(ref); h=normalize_strict_de(hyp)
        rw=r.split(); hw=h.split(); st['N']+=len(rw)
        if not rw: continue
        if not hw:
            st['D']+=len(rw); st['empty']+=1
            for w in rw:
                if isnum(w): st['num_ref']+=1; st['num_err']+=1
                if freq and freq[w]==1: st['rare_ref']+=1; st['rare_err']+=1
            continue
        if len(hw)>3*len(rw): st['runaway']+=1
        o=jiwer.process_words(r,h)
        st['S']+=o.substitutions; st['I']+=o.insertions; st['D']+=o.deletions
        al=o.alignments[0]
        hit=[False]*len(rw)
        # regions of consecutive non-equal chunks
        region=[]
        def flush(region):
            if not region: return
            rs=min(c.ref_start_idx for c in region); re_=max(c.ref_end_idx for c in region)
            hs=min(c.hyp_start_idx for c in region); he=max(c.hyp_end_idx for c in region)
            R_=rw[rs:re_]; H_=hw[hs:he]
            e=sum(max(c.ref_end_idx-c.ref_start_idx,c.hyp_end_idx-c.hyp_start_idx) for c in region)
            st['E_regions']+=e
            if R_ and H_ and ''.join(R_)==''.join(H_) and len(R_)!=len(H_):
                st['compound']+=e
                if len(H_)>len(R_): st['compound_split']+=e
                else: st['compound_merge']+=e
            elif len(R_)==len(H_) and R_:
                near=sum(1 for a,b in zip(R_,H_) if difflib.SequenceMatcher(None,a,b).ratio()>=0.8)
                st['near']+=near
                # number formatting: ref number word vs hyp number word differing
        for c in al:
            if c.type=='equal':
                flush(region); region=[]
                for i in range(c.ref_start_idx,c.ref_end_idx): hit[i]=True
            else: region.append(c)
        flush(region)
        for i,w in enumerate(rw):
            if isnum(w):
                st['num_ref']+=1; st['num_err']+= (not hit[i])
            if freq is not None:
                if freq[w]==1: st['rare_ref']+=1; st['rare_err']+=(not hit[i])
                elif freq[w]>=100: st['freq_ref']+=1; st['freq_err']+=(not hit[i])
    return st
def load(model_dir, sub):
    f=f'{model_dir}/predictions_{sub}.jsonl'
    return [json.loads(l) for l in open(f)]
if __name__=='__main__':
    dirs=sorted(d for d in glob.glob(R+'/2026-1[12]-campaign-*/*') if 'control' not in d and os.path.isdir(d))
    # reference word frequency across the four sets (from first model's refs)
    freq=collections.Counter()
    refs={}
    for sub in SUBS:
        rows=load(dirs[0],sub); refs[sub]=[r['reference'] for r in rows]
        for x in refs[sub]: freq.update(normalize_strict_de(x).split())
    json.dump({s:refs[s] for s in refs},open(os.path.join(HERE,'refs.json'),'w'))
    only=set(sys.argv[1:])  # optional: labels to (re)compute; others are kept from err_box.json
    out=json.load(open(os.path.join(HERE,'err_box.json'))) if only else {}
    for d in dirs:
        lab=d.rsplit('/',1)[1]; per={}
        if only and lab not in only: continue
        for sub in SUBS:
            rows=load(d,sub)
            assert [r['reference'] for r in rows]==refs[sub], (lab,sub)
            per[sub]=dict(analyse([(r['reference'],r.get('prediction') or '') for r in rows],freq))
        out[lab]=per; print(lab, {s:round(100*(v['S']+v['I']+v['D'])/v['N'],2) for s,v in per.items()}, flush=True)
    json.dump(out,open(os.path.join(HERE,'err_box.json'),'w'))
