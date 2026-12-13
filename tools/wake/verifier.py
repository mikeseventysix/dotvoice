# Personal verifier on top of the stock hey_jarvis main model (openWakeWord custom-verifier recipe:
# StandardScaler + LogisticRegression(C) on flattened 16x96 windows).
import sys,glob,wave,numpy as np
import os; S=os.environ.get('WAKE_DATA',os.path.expanduser('~/Work/dot2-wake-data')); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from feat import embs,windows,stock,wtime,live_clips
from raw9 import load9,fw16
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(0)
B=float(sys.argv[1]) if len(sys.argv)>1 else 0.01
def rd(p):
    if p.endswith('.wav'): w=wave.open(p); return np.frombuffer(w.readframes(w.getnframes()),np.int16)
    return np.frombuffer(open(p,'rb').read(),np.int16)
def stream(a): E,pl=embs(a); X=windows(E); return X.astype(np.float32),np.array([wtime(j,pl) for j in range(len(X))])
v1=load9(S+'/run1.raw'); room=fw16(v1[:,6],24).astype(float)
fr=room[:len(room)//1280*1280].reshape(-1,1280); r=np.sqrt((fr**2).mean(1)); nf=np.percentile(r,20)
idx=np.where(r>nf*3)[0]; quiet=np.ones(len(room),bool)
for i in idx: quiet[max(0,(i-12)*1280):(i+20)*1280]=False
room=room[quiet]; print('тихий фон комнаты, с:',len(room)/16000)
def tts_streams(files,gains=(1.0,0.25,0.06)):
    out=[]
    for p in files:
        a=(rd(p) if isinstance(p,str) else p).astype(float)
        if len(a)<8000: continue
        for g in gains:
            st=rng.integers(0,len(room)-len(a)-48000); bg=room[st:st+len(a)+48000].copy(); bg[24000:24000+len(a)]+=a*g
            out.append(stream(np.clip(bg,-32768,32767).astype(np.int16)))
    return out
d=np.load(S+'/ds.npz')
VAL_RADIO=('vesti','kroq')
P=[];N=[]
for k in ('run1','run1_mix'):
    X=d[k+'_X'].astype(np.float32); y=d[k+'_y']; P.append(X[y==1]); N.append(X[y==0])
N.append(d['talkA_X'].astype(np.float32))
for k in d.files:
    if k.startswith('radio_') and k.endswith('_X') and not any(r in k for r in VAL_RADIO): N.append(d[k].astype(np.float32))
tr_tts=tts_streams(sorted(glob.glob(S+'/ttsneg/t*.pcm'))+sorted(glob.glob(S+'/ttsneg/mm*.wav')))
for X,_ in tr_tts: N.append(X)
music={}
for p in sorted(glob.glob(S+'/neg2/*.wav')):
    X,T=stream(rd(p)); k=p.split('/')[-1][:-4]; cut=T<600
    N.append(X[cut])
    if (~cut).sum()>10: music[k]=(X[~cut],T[~cut])
# The owner talking without the wake word. owner/*.wav: any recording (a phone is fine), cut
# into 6 s pieces (the room background is ~10 s) laid over that background at two
# distances; every fourth piece is held out. live/audio: the owner's phrases to the speaker as the Echo heard them (the
# journal), the first second dropped (the tail of the wake word); every fourth held out.
def owner_pieces():
    out=[]
    for p in sorted(glob.glob(S+'/owner/*.wav')):
        a=rd(p); out+=[a[i:i+96000] for i in range(0,len(a)-16000,96000)]
    return out
OW=owner_pieces(); ow_tr=tts_streams([a for i,a in enumerate(OW) if i%4!=3],(1.0,0.3)); ow_val=tts_streams([a for i,a in enumerate(OW) if i%4==3],(1.0,0.3))
for X,_ in ow_tr: N.append(X)
JP=[rd(p)[16000:] for p in sorted(glob.glob(os.environ.get('WAKE_LIVE',S+'/live')+'/audio/*.wav'))]
JP=[a for a in JP if len(a)>=8000]
jp_tr=[stream(a) for i,a in enumerate(JP) if i%4!=3]; jp_val=[stream(a) for i,a in enumerate(JP) if i%4==3]
for X,_ in jp_tr: N.append(X)
print(f'речь хозяина: записи {len(OW)} кусков по 6 с, фразы колонке {len(JP)} (на проверку {len(ow_val)//2} и {len(jp_val)})')

# Clips from the speaker itself (tools/wake/README.md, "Wake clips"): every fourth is held
# out for the check below, the rest are trained on.
LIVE=os.environ.get('WAKE_LIVE',S+'/live')
LP,LN=live_clips(LIVE)
P+=[X for i,(_,X,_) in enumerate(LP) if i%4!=3]; NH=[X for i,(_,X,_) in enumerate(LN) if i%4!=3]
live_pos=[X for i,(_,X,_) in enumerate(LP) if i%4==3]; live_neg=[(X,T) for i,(_,X,T) in enumerate(LN) if i%4==3]
print(f'клипы с колонки: слово {len(LP)}, другое {len(LN)} (на проверку {len(live_pos)} и {len(live_neg)})')

# Variants of those clips: what almost woke the speaker (and the owner's real wakes) heard a
# little differently — faster or slower (the pitch moves with it), with room echo, quieter or
# louder, over the room background, a bit earlier or later. The held-out clips give WAKE_AUG
# variants each for the check (0 = off), so the check never sees a trained clip.
# Training on variants of the training clips (WAKE_AUG_POS / WAKE_AUG_NEG per clip) is off by
# default: on 12.12.2026 it found 85-88 of 140 held-out wake variants instead of 51, but woke
# on 1-2 of 100 near-miss variants and on one owner phrase at 0.9 (6 runs, weights 5-50, C
# 0.001-0.01); negatives alone only moved the curve (46 found, 0 false). Kept for retries.
AUG=int(os.environ.get('WAKE_AUG','20'))
AUG_POS=int(os.environ.get('WAKE_AUG_POS','0')); AUG_NEG=int(os.environ.get('WAKE_AUG_NEG','0'))
# Weight of the speaker's own near misses (the clips and their variants) against the rest of
# the negatives: there are ~160 k other windows, and without a weight these few hard ones drown.
HARD_W=float(os.environ.get('WAKE_HARD_W','1'))
import json
_off={}
for l in open(LIVE+'/wakes.jsonl',encoding='utf-8'):
    w=json.loads(l) if l.strip() else {}
    if w.get('clip'): _off[w['clip']]=w.get('offset_ms',2000)/1000
def variants(a,o,n,r):
    """n changed copies of int16 clip a; o = time of the scored frame (s). -> [(audio, o')]"""
    a=a.astype(float); out=[]
    for _ in range(n):
        sp=r.uniform(0.9,1.1); x=np.interp(np.arange(0,len(a)-1,sp),np.arange(len(a)),a)
        if r.random()<0.6:
            rt=r.uniform(0.15,0.6); t=np.arange(int(rt*16000))/16000
            h=r.standard_normal(len(t))*np.exp(-6.9*t/rt)*r.uniform(0.05,0.3); h[0]=1
            y=np.convolve(x,h)[:len(x)]; x=y*np.sqrt((x**2).mean()/max((y**2).mean(),1e-9))
        x=x*10**(r.uniform(-6,6)/20)
        if r.random()<0.7:
            st=r.integers(0,len(room)-len(x)-1600); x=x+room[st:st+len(x)]*r.uniform(0.5,2.0)
        sh=int(r.integers(-1600,1601))
        x=np.r_[room[:sh]*r.uniform(0.5,2.0),x] if sh>0 else x[-sh:]
        out.append((np.clip(x,-32768,32767).astype(np.int16),o/sp+sh/16000))
    return out
def aug_windows(items,n,seed,nneg=None):
    """items: [(name, label)] -> (positive window sets, [(X, T)] negative streams)."""
    r=np.random.default_rng(seed); pos,neg=[],[]
    for nm,lab in items:
        k=n if lab=='wake' or nneg is None else nneg
        for x,o in variants(rd(LIVE+'/wake-audio/'+nm),_off.get(nm,2.0),k,r):
            X,T=stream(x)
            if lab=='wake': pos.append(X[(T>=o-0.32)&(T<=o+0.16)])
            else: neg.append((X[T>=1.9],T[T>=1.9]))
    return pos,neg
aug_pos,aug_neg=[],[]
if AUG_POS or AUG_NEG:
    tr=[(nm,'wake') for i,(nm,_,_) in enumerate(LP) if i%4!=3]+[(nm,'not') for i,(nm,_,_) in enumerate(LN) if i%4!=3]
    tp,tn=aug_windows(tr,AUG_POS,1,AUG_NEG); P+=tp; NH+=[X for X,_ in tn]
    print(f'варианты клипов на обучение: слово {len(tp)}, другое {len(tn)}')
if AUG:
    ho=[(nm,'wake') for i,(nm,_,_) in enumerate(LP) if i%4==3]+[(nm,'not') for i,(nm,_,_) in enumerate(LN) if i%4==3]
    aug_pos,aug_neg=aug_windows(ho,AUG,2)
    print(f'варианты отложенных клипов на проверку: слово {len(aug_pos)}, другое {len(aug_neg)}')
Xp=np.concatenate(P); Xh=np.concatenate(NH) if NH else np.zeros((0,16,96),np.float32); Xn=np.concatenate(N+[Xh])
pp=stock(Xp)[0]; Xp=Xp[pp>=B]
print(f'B={B}: позитивов {len(Xp)}, негативов {len(Xn)} (из них почти-срабатываний {len(Xh)}, вес {HARD_W})')
sc=StandardScaler().fit(np.concatenate([Xp,Xn]).reshape(len(Xp)+len(Xn),-1))
C=float(sys.argv[2]) if len(sys.argv)>2 else 0.001
sw=np.r_[np.ones(len(Xp)),np.ones(len(Xn)-len(Xh)),np.full(len(Xh),HARD_W)]
lr=LogisticRegression(random_state=0,max_iter=3000,C=C,class_weight='balanced').fit(sc.transform(np.concatenate([Xp,Xn]).reshape(len(Xp)+len(Xn),-1)),np.r_[np.ones(len(Xp)),np.zeros(len(Xn))],sample_weight=sw)
def comb(X):
    p1=stock(X)[0]; v=lr.predict_proba(sc.transform(X.reshape(len(X),-1)))[:,1]; return np.where(p1>=B,v,p1)
def events(s,T,thr,nf=2):
    ev=[]; run=0
    for i,x in enumerate(s):
        run=run+1 if x>=thr else 0
        if run==nf and (not ev or T[i]-ev[-1]>2.0): ev.append(T[i])
    return ev
anch=list(d['anch_run2']); v2=load9(S+'/run2.raw'); Xv,Tv=stream(fw16(v2[:,6],24)); talk=Tv>137.5
val={'радио vesti/kroq':[stream(rd(S+f'/neg/{k}.wav')) for k in VAL_RADIO],
     'голос ассистента (другие голоса)':tts_streams(sorted(glob.glob(S+'/tts2/*.pcm'))+sorted(glob.glob(S+'/tts2/m*.wav'))),
     'рэп/трэп/русрадио (5 мин каждая)':list(music.values())}
if ow_val: val['твоя речь (записи owner/)']=ow_val
if jp_val: val['твои фразы колонке']=jp_val
models={'стандарт+их проверка':lambda X: stock(X)[2],'стандарт без проверки':lambda X: stock(X)[0],'стандарт+наша проверка (новая)':comb,'на колонке':lambda X: np.array([_cur.run(None,{_cur.get_inputs()[0].name:x[None]})[0].ravel()[0] for x in X])}
_cur_path=os.environ.get('WAKE_CURRENT',os.path.dirname(os.path.abspath(__file__))+'/hey_jarvis_dot2v2.onnx')  # the model on the speaker
if os.path.exists(_cur_path): import onnxruntime as _o; _cur=_o.InferenceSession(_cur_path)
else: models.pop('на колонке')
hours={k:sum(len(T) for _,T in v)*0.08/3600 for k,v in val.items()}; hours['твоя речь']=talk.sum()*0.08/3600
print('часы проверки:',{k:round(h*60,1) for k,h in hours.items()},'мин')
for name,f in models.items():
    sv=f(Xv); vs={k:[(f(X),T) for X,T in v] for k,v in val.items()}
    print('==',name)
    for thr in (0.15,0.3,0.5,0.7,0.9,0.95,0.98):
        ev=events(sv,Tv,thr); hit=sum(any(a-1.6<=e<=a+0.8 for e in ev) for a in anch)
        fp={k:sum(len(events(s,T,thr)) for s,T in v) for k,v in vs.items()}; fp['твоя речь']=len(events(sv[talk],Tv[talk],thr))
        lv=''
        if live_pos or live_neg:
            lh=sum(len(X)>0 and f(X).max()>=thr for X in live_pos); lf=sum(len(events(f(X),T,thr))>0 for X,T in live_neg)
            lv=f'  клипы: найдено {lh}/{len(live_pos)}, сработала на {lf}/{len(live_neg)}'
        if aug_pos or aug_neg:
            ah=sum(len(X)>0 and f(X).max()>=thr for X in aug_pos); af=sum(len(events(f(X),T,thr))>0 for X,T in aug_neg)
            lv+=f'  варианты: найдено {ah}/{len(aug_pos)}, сработала на {af}/{len(aug_neg)}'
        print(f'  порог {thr:.2f}: найдено {hit}/{len(anch)}  ложных: '+', '.join(f'{k} {n}' for k,n in fp.items())+lv)
OUT=os.environ.get('WAKE_OUT',S+'/hey_jarvis_dot2v.onnx')
import pickle; pickle.dump((B,sc,lr),open(OUT[:-5]+f'_B{B}_C{C}.pkl','wb'))

import onnx, onnxruntime as ort
from onnx import helper as oh, numpy_helper as nh, TensorProto as TP
m=onnx.load(S+'/models/hey_jarvis_v0.1.onnx'); g=m.graph
keep=[]; 
for n in g.node:
    keep.append(n)
    if 'p1.1' in n.output: break
used={i for n in keep for i in n.input}
inits=[t for t in g.initializer if t.name in used]
w=(lr.coef_[0]/sc.scale_).astype(np.float32)[None,:]; b=np.array([lr.intercept_[0]-(lr.coef_[0]*sc.mean_/sc.scale_).sum()],np.float32)
inits+=[nh.from_array(w,'dot2v.weight'),nh.from_array(b,'dot2v.bias'),nh.from_array(np.array(B,np.float32).reshape(1,1),'dot2v.gate')]
keep+=[oh.make_node('Gemm',['input','dot2v.weight','dot2v.bias'],['dot2v.logit'],transB=1),
       oh.make_node('Sigmoid',['dot2v.logit'],['dot2v.p']),
       oh.make_node('GreaterOrEqual',['p1.1','dot2v.gate'],['dot2v.cond']),
       oh.make_node('Where',['dot2v.cond','dot2v.p','p1.1'],['53'])]
ng=oh.make_graph(keep,'hey_jarvis_dot2v',list(g.input),list(g.output),inits)
nm=oh.make_model(ng,opset_imports=[oh.make_opsetid('',13)]); nm.ir_version=7
onnx.checker.check_model(nm); out=OUT; onnx.save(nm,out)
se=ort.InferenceSession(out); o=np.array([se.run(None,{'x.1':x[None]})[0][0,0] for x in Xv]); r=comb(Xv)
print('ONNX vs numpy max diff',np.abs(o-r).max(), 'size',len(open(out,'rb').read()))
