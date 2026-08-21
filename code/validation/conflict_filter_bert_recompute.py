# -*- coding: utf-8 -*-
"""#2 & #3 versi PENUH: jalankan BERT di review yang dibuang conflict-filter, lapor angka asli."""
import pandas as pd, numpy as np, re, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
ROOT=Path("D:/Semester 6/Bismillah Skripsi")

GAMES=[('Action_Adventure','Cyberpunk_2077'),('Action_Adventure','GTA_V'),('Action_Adventure','RDR2'),
 ('FPS','apex'),('FPS','cs2'),('FPS','pubg'),('RPG','BG3'),('RPG','Elden_Ring'),('RPG','Witcher_3'),
 ('Simulation','Euro_Truck_Simulator_2'),('Simulation','Stardew_Valley'),('Simulation','Terraria'),
 ('Strategy','Civ_VI'),('Strategy','Dota2'),('Strategy','Warhammer_III')]
COMPETITIVE={"cs2","apex","pubg","Dota2"}
STRONG_NEG=["worst","trash","garbage","terrible","awful","horrible","shit","crap","pathetic","useless","broken","unplayable","scam","waste","boring","cancer","toxic","buggy","crash","refund","disappointed","sucks","rubbish","dead game","fraud","ripoff","disaster","abysmal","disgusting","worthless","dumpster fire","do not buy","dont buy","stay away","do not recommend"]
STRONG_NEG_COMP=["full of cheaters","full of hackers","cheater","hacker","wallhack","aimbot","cheating","valve does nothing","server is garbage","server sucks","server awful","hitbox broken","bad netcode","unbalanced","pay to win","matchmaking broken","matchmaking terrible","matchmaking awful","smurfs everywhere","account buyer","ruined by","ruined game","dead game","dying game","game is dead","never playing again","worst fps","worst moba","worst game ever","complete garbage","absolute garbage","total garbage","absolute trash","complete trash","total trash","terrible community","toxic community","worst community"]
STRONG_POS=["amazing","excellent","masterpiece","brilliant","fantastic","outstanding","perfect","awesome","incredible","wonderful","phenomenal","magnificent","flawless","superb","exceptional","best game","best ever","highly recommend","must buy","must play","love this game","love it","gem","goat","greatest of all time","10/10","100/100"]
NEG_THRESH=POS_THRESH=2
def cnt(t,kws):
    if not isinstance(t,str): return 0
    tl=t.lower(); return sum(1 for kw in kws if re.search(r"\b"+re.escape(kw)+r"\b",tl))
def is_conf(t,v,neg):
    if v is True or v==1 or str(v).lower()=="true": return cnt(t,neg)>=NEG_THRESH
    return cnt(t,STRONG_POS)>=POS_THRESH
def bclass(star): return 'Positive' if star>=4 else ('Negative' if star<=2 else 'Neutral')
def vclass(v): return 'Positive' if (v is True or v==1 or str(v).lower()=='true') else 'Negative'

# ---- VALIDASI resep polar agreement di sampel 10k ----
print("=== VALIDASI polar agreement (sampel 10k) ===")
val=[]
for genre,game in GAMES:
    s=pd.read_csv(ROOT/"Sentiment Results"/genre/f"{game}_sentiment.csv",usecols=['bert_star','voted_up'])
    s['bc']=s['bert_star'].map(bclass); s['vc']=s['voted_up'].map(vclass)
    pol=s[s.bc!='Neutral']; agr=(pol.bc==pol.vc).mean()*100
    val.append({'game':game,'polar_agr_sample':round(agr,2)})
V=pd.DataFrame(val); print('mean polar agr sampel:',round(V.polar_agr_sample.mean(),2),'(target 86.76)')

# ---- kumpulkan review yang DIBUANG conflict-filter ----
removed=[]
for genre,game in GAMES:
    df=pd.read_csv(ROOT/"Clean Data V3"/genre/f"{game}_clean.csv",low_memory=False).drop_duplicates(subset=["review_clean"]).reset_index(drop=True)
    comp=game in COMPETITIVE; neg_full=STRONG_NEG+(STRONG_NEG_COMP if comp else [])
    for _,r in df.iterrows():
        cf=is_conf(r['review_clean'],r['voted_up'],neg_full)
        if cf:
            cb=is_conf(r['review_clean'],r['voted_up'],STRONG_NEG)
            removed.append({'game':game,'genre':genre,'text':str(r['review_clean']),'voted_up':r['voted_up'],'extra_comp':(comp and not cb)})
Rm=pd.DataFrame(removed); print('\nreview dibuang total:',len(Rm),'| extra-comp:',int(Rm.extra_comp.sum()))

# ---- BERT di review yang dibuang ----
import torch
from transformers import pipeline
dev=0 if torch.cuda.is_available() else -1
print('device:', 'GPU' if dev==0 else 'CPU')
clf=pipeline("sentiment-analysis",model="nlptown/bert-base-multilingual-uncased-sentiment",device=dev,truncation=True,max_length=512)
texts=Rm['text'].fillna("").tolist()
stars=[]
for i in range(0,len(texts),64):
    for res in clf(texts[i:i+64],batch_size=64):
        stars.append(int(res['label'].split()[0]))
    if i%512==0: print(f'  BERT {min(i+64,len(texts))}/{len(texts)}')
Rm['bert_star']=stars; Rm['bc']=Rm['bert_star'].map(bclass); Rm['vc']=Rm['voted_up'].map(vclass)
Rm.to_csv(ROOT/"Forecast Results Expanding Window"/"conflict_removed_bert.csv",index=False)

# ---- #2 : polar agreement pada sampel UNION review dibuang ----
print("\n=== #2 POLAR AGREEMENT (sampel + review dibuang = tanpa conflict-filter) ===")
rows=[]
for genre,game in GAMES:
    s=pd.read_csv(ROOT/"Sentiment Results"/genre/f"{game}_sentiment.csv",usecols=['bert_star','voted_up'])
    s['bc']=s['bert_star'].map(bclass); s['vc']=s['voted_up'].map(vclass)
    add=Rm[Rm.game==game][['bert_star','bc','vc']]
    comb=pd.concat([s[['bert_star','bc','vc']],add],ignore_index=True)
    def polagr(d):
        p=d[d.bc!='Neutral']; return (p.bc==p.vc).mean()*100
    rows.append({'game':game,'agr_filtered':round(polagr(s),2),'agr_unfiltered':round(polagr(comb),2),'n_added':len(add)})
A=pd.DataFrame(rows); print(A.to_string(index=False))
print(f"\nMEAN polar agr: filtered={A.agr_filtered.mean():.2f}%  ->  UNFILTERED={A.agr_unfiltered.mean():.2f}%")

# ---- #3 : UPS tanpa leksikon kompetitif (tambah balik extra-comp) ----
print("\n=== #3 UPS tanpa game-specific lexicon (genre pattern) ===")
def cat(u): return 'Positive' if u>=3.5 else ('Mixed' if u>=2.5 else 'Negative')
rows3=[]
for genre,game in GAMES:
    t=pd.read_csv(ROOT/"Topic Results"/genre/f"{game}_topics.csv",usecols=['bert_star'])
    ups_now=t['bert_star'].mean()
    extra=Rm[(Rm.game==game)&(Rm.extra_comp)]['bert_star']
    ups_noLex=pd.concat([t['bert_star'],extra]).mean() if len(extra) else ups_now
    rows3.append({'game':game,'genre':genre,'UPS_now':round(ups_now,3),'UPS_noCompLex':round(ups_noLex,3),'n_extra':len(extra)})
G=pd.DataFrame(rows3)
G['gkey']=G.genre
gm=G.groupby('gkey')[['UPS_now','UPS_noCompLex']].mean().round(3)
print(G.to_string(index=False))
print("\nGenre mean UPS (now vs tanpa comp-lexicon):"); print(gm.to_string())
