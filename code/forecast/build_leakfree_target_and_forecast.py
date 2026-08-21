# -*- coding: utf-8 -*-
"""Opsi B: target forecast bebas-leakage = mean(bert_star) SEMUA review/minggu (tanpa buang outlier BERTopic).
Bandingkan MAE: target LAMA (leaky, buang outlier) vs BERSIH (semua review).
Validasi: MAE leaky harus ~= all_games_evaluation.csv resmi."""
import pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression

ROOT = Path(r"D:/Semester 6/Bismillah Skripsi")
HORIZON, N_SPLITS, DAMPING = 4, 5, 0.7

GAMES = [
    ("Action_Adventure","Cyberpunk_2077"),("Action_Adventure","GTA_V"),("Action_Adventure","RDR2"),
    ("FPS","apex"),("FPS","cs2"),("FPS","pubg"),
    ("RPG","BG3"),("RPG","Elden_Ring"),("RPG","Witcher_3"),
    ("Simulation","Euro_Truck_Simulator_2"),("Simulation","Stardew_Valley"),("Simulation","Terraria"),
    ("Strategy","Civ_VI"),("Strategy","Dota2"),("Strategy","Warhammer_III"),
]

def ma_ew(yt,h): return np.full(h, float(yt.mean()))
def lr_ew(yt,h):
    t=np.arange(len(yt)).reshape(-1,1); m=LinearRegression().fit(t,yt)
    s=float(m.coef_[0])*DAMPING; last=float(yt[-1])
    return np.array([last+s*(j+1) for j in range(h)])
def naive(yt,h): return np.full(h, float(yt[-1]))

def wf(y, f):
    tscv=TimeSeriesSplit(n_splits=N_SPLITS, test_size=HORIZON); maes=[]
    for tr,te in tscv.split(y):
        yhat=f(y[tr], len(te)); maes.append(np.mean(np.abs(y[te]-yhat)))
    return float(np.mean(maes))

def weekly(df, drop_outlier):
    d = df[df.topic_id!=-1] if drop_outlier else df
    g = d.groupby('week').agg(mps=('bert_star','mean')).sort_index()
    return g['mps'].to_numpy()

official = pd.read_csv(ROOT/"Forecast Results Expanding Window"/"all_games_evaluation.csv")
off_ma = {r['game']: r['MAE'] for _,r in official[official.method=='MA_ExpandingWindow'].iterrows()}

rows=[]
for genre,game in GAMES:
    df = pd.read_csv(ROOT/"Topic Results"/genre/f"{game}_topics.csv", usecols=['datetime','bert_star','topic_id'])
    df['week']=pd.to_datetime(df['datetime']).dt.to_period('W-SUN').apply(lambda p:p.start_time)
    outl = (df.topic_id==-1).mean()*100
    yL, yC = weekly(df, True), weekly(df, False)
    rows.append({
        'game':game,'genre':genre,'outlier%':round(outl,1),'weeks':len(yL),
        'MA_leaky':round(wf(yL,ma_ew),4),'MA_official':off_ma.get(game,np.nan),
        'MA_clean':round(wf(yC,ma_ew),4),
        'Naive_clean':round(wf(yC,naive),4),'LR_clean':round(wf(yC,lr_ew),4),
    })

R=pd.DataFrame(rows)
R['val_ok']=(R['MA_leaky']-R['MA_official']).abs()<0.0005
print("=== VALIDASI + HASIL BERSIH (15 game) ===")
print(R.to_string(index=False))
print("\nValidasi leaky==official:", R['val_ok'].sum(),'/',len(R))
print("\n--- RATA-RATA MAE ---")
print("MA leaky (lama, official):", round(R['MA_official'].mean(),4))
print("MA CLEAN (bebas-leakage) :", round(R['MA_clean'].mean(),4))
print("Naive clean              :", round(R['Naive_clean'].mean(),4))
print("LR clean                 :", round(R['LR_clean'].mean(),4))
win = (R['MA_clean']<R[['Naive_clean','LR_clean']].min(axis=1)).sum()
print(f"\nMA_clean menang vs kedua baseline: {win}/15")
wN=(R['MA_clean']<R['Naive_clean']).sum(); wL=(R['MA_clean']<R['LR_clean']).sum()
print(f"  vs Naive: {wN}/15 | vs LR: {wL}/15")
R.to_csv(ROOT/"Forecast Results Expanding Window"/"leakfree_comparison.csv", index=False)
print("\nsaved: Forecast Results Expanding Window/leakfree_comparison.csv")
