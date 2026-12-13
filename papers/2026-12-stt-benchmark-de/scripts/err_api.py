import collections
import glob
import json
import os
import sys

sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','tables')
import jiwer
from err import R, analyse, load, normalize_strict_de

from raven_eval_core.entities import entity_hit_rate

S=HERE+'/'
refs=json.load(open(S+'refs.json'))
C2S={'avemio-german-mixed-test':'avemio-german-mixed-test','fleurs-de':'fleurs','mls-german':'mls-de','voxpopuli-de':'voxpopuli-de'}
api=json.load(open(S+'api_subset.json'))
freq=collections.Counter()
for s in refs:
    for x in refs[s]: freq.update(normalize_strict_de(x).split())
fx=[f for f,_,_ in next(iter(api.values()))]
def ref_of(f):
    c,i=f.split('#'); return refs[C2S[c]][int(i)]
NOTX={'dashscope-qwen3-asr-flash-filetrans','dashscope-qwen3-omni-flash','dashscope-qwen3-omni-turbo','mistral-voxtral-mini-2507','openai-gpt-4o-audio-preview','openai-gpt-4o-transcribe-diarize','openai-whisper-1'}
# 1) alignment check: recompute row WER vs DB
maxdiff=0; bad=0; n=0
for m,rows in api.items():
    for f,w,t in rows:
        if t is None and m in NOTX: continue  # no stored hypothesis (runs before 2026-09); WER from the run itself
        r=normalize_strict_de(ref_of(f)); h=normalize_strict_de(t or '')
        mine= jiwer.wer(r,h) if (r and h) else (1.0 if r or h else 0.0)
        d=abs(mine-w); maxdiff=max(maxdiff,d); bad+= d>1e-4; n+=1
print('rows',n,'mismatch>1e-4',bad,'maxdiff',maxdiff)
# 2) error analysis on subset for api + box models
res={}
NOTX={'dashscope-qwen3-asr-flash-filetrans','dashscope-qwen3-omni-flash','dashscope-qwen3-omni-turbo','mistral-voxtral-mini-2507','openai-gpt-4o-audio-preview','openai-gpt-4o-transcribe-diarize','openai-whisper-1'}
for m,rows in api.items():
    if m in NOTX or m in EXCLUDED: continue  # Two commercial APIs whose terms prohibit publishing benchmarks are excluded; see paper §Method.
    pairs=[(ref_of(f),t or '') for f,_,t in rows]
    st=dict(analyse(pairs,freq)); e=entity_hit_rate([p[0] for p in pairs],[p[1] for p in pairs])
    st['ent_hit']=e.hit_rate_pct; st['n_ent']=e.n_entities; res[m]=st
dirs=sorted(d for d in glob.glob(R+'/2026-1[12]-campaign-*/*') if 'control' not in d and os.path.isdir(d))
cache={}
for d in dirs:
    lab='box:'+d.rsplit('/',1)[1]; pairs=[]
    for f in fx:
        c,i=f.split('#'); sub=C2S[c]
        if (d,sub) not in cache: cache[(d,sub)]=load(d,sub)
        row=cache[(d,sub)][int(i)]; assert row['reference']==ref_of(f)
        pairs.append((row['reference'],row.get('prediction') or ''))
    st=dict(analyse(pairs,freq)); e=entity_hit_rate([p[0] for p in pairs],[p[1] for p in pairs])
    st['ent_hit']=e.hit_rate_pct; st['n_ent']=e.n_entities; res[lab]=st
json.dump(res,open(S+'err_subset.json','w'))
for m,t in sorted(res.items(), key=lambda kv:(kv[1]['S']+kv[1]['I']+kv[1]['D'])/kv[1]['N']):
    E=t['S']+t['I']+t['D']
    print(m[:40].ljust(40), round(100*E/t['N'],2), 'SID',*(round(100*t[k]/E) for k in 'SID'),'cmp',round(100*t.get('compound',0)/E,1),'near',round(100*t.get('near',0)/max(t['S'],1)),'ent',round(t['ent_hit'],1),t['n_ent'],'rare',round(100*t['rare_err']/t['rare_ref'],1),t['rare_ref'],'freq',round(100*t['freq_err']/t['freq_ref'],1),'run',t.get('runaway',0),'empty',t.get('empty',0))
