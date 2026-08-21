# -*- coding: utf-8 -*-
import pandas as pd, numpy as np, re
from pathlib import Path
from scipy.stats import spearmanr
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

def cnt(text,kws):
    if not isinstance(text,str): return 0
    t=text.lower(); return sum(1 for kw in kws if re.search(r"\b"+re.escape(kw)+r"\b",t))
def is_conflict(text,voted,neg_vocab):
    if voted is True or voted==1 or str(voted).lower()=="true":
        return cnt(text,neg_vocab)>=NEG_THRESH
    return cnt(text,STRONG_POS)>=POS_THRESH

# ---------- #2 & #3 : fraksi conflict filter ----------
rows=[]
for genre,game in GAMES:
    fp=ROOT/"Clean Data V3"/genre/f"{game}_clean.csv"
    df=pd.read_csv(fp,low_memory=False).drop_duplicates(subset=["review_clean"]).reset_index(drop=True)
    n=len(df); comp=game in COMPETITIVE
    neg_full=STRONG_NEG+(STRONG_NEG_COMP if comp else [])
    m_full=df.apply(lambda r:is_conflict(r["review_clean"],r["voted_up"],neg_full),axis=1)
    m_base=df.apply(lambda r:is_conflict(r["review_clean"],r["voted_up"],STRONG_NEG),axis=1)
    nf=int(m_full.sum()); nb=int(m_base.sum())
    rows.append({'game':game,'competitive':comp,'n_dedup':n,'n_conflict_full':nf,
                 'pct_removed':round(nf/n*100,2),'extra_from_comp_vocab':nf-nb,
                 'pct_extra_comp':round((nf-nb)/n*100,2)})
R=pd.DataFrame(rows)
print("=== #2/#3 CONFLICT-FILTER REMOVAL (Clean Data V3, dedup) ===")
print(R.to_string(index=False))
mean_r=R['pct_removed'].mean()
print(f"\nMean % removed by conflict filter: {mean_r:.2f}%  (max {R['pct_removed'].max():.2f}%)")
print(f"WORST-CASE polar-agreement lower bound = 86.76% x (1 - {mean_r/100:.4f}) = {86.76*(1-mean_r/100):.2f}%")
comp=R[R.competitive]
print(f"\nCompetitive games: extra removed by competitive-only vocab = mean {comp['pct_extra_comp'].mean():.2f}% (max {comp['pct_extra_comp'].max():.2f}%)")

# ---------- #6 : Spearman UPS vs positive-vote ----------
u=[]; v=[]; names=[]
for genre,game in GAMES:
    df=pd.read_csv(ROOT/"Topic Results"/genre/f"{game}_topics.csv",usecols=['bert_star','voted_up'])
    ups=df['bert_star'].mean()
    vp=(df['voted_up'].astype(str).str.lower().isin(['true','1'])).mean()*100
    u.append(ups); v.append(vp); names.append(game)
rho,p=spearmanr(u,v)
print("\n=== #6 SPEARMAN: UPS vs % positive vote (15 games) ===")
for n_,a,b in sorted(zip(names,u,v),key=lambda x:-x[1]):
    print(f"  {n_:24s} UPS={a:.3f}  pos_vote={b:.1f}%")
print(f"\nSpearman rho = {rho:.3f} (p = {p:.4f})")
