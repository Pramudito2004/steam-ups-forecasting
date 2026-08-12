# -*- coding: utf-8 -*-
"""Regenerate case-study attribution figures with the COMPLETE symmetric
decomposition: each topic bar = within-topic (solid) + composition (hatched).
Bar length = dC_k = wbar*(sS-sL) + sbar*(wS-wL); Sum_k dC_k = dUPS exactly."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from openpyxl import load_workbook

BASE  = Path("D:/Semester 6/Bismillah Skripsi")
ANNOT = BASE / "Anotasi Topik" / "Topic_Labeling_Anotasi_cek2.xlsx"
OUT   = BASE / "Figur & Tabel"

NORMALISE = {"Gta":"GTA","Cd":"CD","Dlc":"DLC","Rpg":"RPG","Fps":"FPS",
             "Rtx":"RTX","Cdpr":"CDPR","Hihgly":"Highly"}

CONFIGS = [
    dict(key="cs2", sheet="Counter-Strike 2",
         csv=BASE/"Forecast Results Expanding Window/FPS/cs2_topic_attribution.csv",
         title="Counter-Strike 2 \u2014 Topic Contributions to Recent UPS Change",
         top_n=None, figsize=(10.5,3.0)),
    dict(key="stardew", sheet="Stardew Valley",
         csv=BASE/"Forecast Results Expanding Window/Simulation/Stardew_Valley_topic_attribution.csv",
         title="Stardew Valley \u2014 Top-12 Topic Contributions to Recent UPS Change",
         top_n=12, figsize=(11,6.4)),
    dict(key="cyberpunk", sheet="Cyberpunk 2077",
         csv=BASE/"Forecast Results Expanding Window/Action_Adventure/Cyberpunk_2077_topic_attribution.csv",
         title="Cyberpunk 2077 \u2014 Top-12 Topic Contributions to Recent UPS Change",
         top_n=12, figsize=(11,6.4)),
]

def _norm(label):
    s=" ".join(str(label).split())
    for bad,good in NORMALISE.items():
        s=" ".join(good if w==bad else w for w in s.split(" "))
    return s

def load_labels(sheet):
    ws=load_workbook(ANNOT, data_only=True)[sheet]
    out={}
    for r in range(2, ws.max_row+1):
        tid,lab=ws.cell(r,2).value, ws.cell(r,8).value
        if tid is not None and lab is not None:
            out[int(tid)]=_norm(lab)
    return out

GREEN="#2e7d32"; RED="#c62828"
BLUE="#1565c0"; ORANGE="#ef6c00"

def build(cfg):
    labels=load_labels(cfg["sheet"])
    df=pd.read_csv(cfg["csv"])
    df["delta_contribution"]=pd.to_numeric(df["delta_contribution"], errors="coerce")
    df=df.dropna(subset=["delta_contribution"]).copy()
    N=df["n_reviews_total"].sum()
    df["w_long"]=df["n_reviews_total"]/N
    df["w_short"]=df["weight_recent"]
    df["sS"]=df["mps_short_MA"]; df["sL"]=df["mps_long_MA"]
    df["wbar"]=(df["w_short"]+df["w_long"])/2
    df["sbar"]=(df["sS"]+df["sL"])/2
    df["within"]=df["wbar"]*(df["sS"]-df["sL"])
    df["share"] =df["sbar"]*(df["w_short"]-df["w_long"])
    df["dc"]=df["within"]+df["share"]

    pos_total=df.loc[df["dc"]>0,"dc"].sum()
    neg_total=-df.loc[df["dc"]<0,"dc"].sum()
    net=df["dc"].sum()
    sum_within=df["within"].sum(); sum_share=df["share"].sum()

    df["abs"]=df["dc"].abs()
    top=df if cfg["top_n"] is None else df.nlargest(cfg["top_n"],"abs")
    top=top.sort_values("dc")

    names=[labels.get(int(r.topic_id), f"Topic {int(r.topic_id)}") for r in top.itertuples()]
    within=top["within"].tolist(); share=top["share"].tolist(); dc=top["dc"].tolist()

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.linewidth":0.8})
    fig,ax=plt.subplots(figsize=cfg["figsize"], dpi=200)
    y=list(range(len(names)))
    xmax=max(abs(min(dc)),abs(max(dc)))
    for i,(w,s,t) in enumerate(zip(within,share,dc)):
        # component-coloured stacked bars: within (blue) then composition (orange)
        ax.barh(i, w, color=BLUE, edgecolor="black", linewidth=0.5, height=0.62, zorder=3)
        ax.barh(i, s, left=w, color=ORANGE, edgecolor="black", linewidth=0.5, height=0.62, zorder=3)
        # net marker at total dC_k
        ax.plot([t], [i], marker="D", color="black", markersize=6,
                markerfacecolor="white", markeredgewidth=1.4, zorder=6)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=11)
    ax.axvline(0, color="black", linewidth=0.9, zorder=4)

    pad=xmax*0.03
    for i,t in enumerate(dc):
        if t>=0:
            s_share=t/pos_total*100 if pos_total else 0
            ax.text(max(t, max(within[i],within[i]+share[i]))+pad, i,
                    f"net {t:+.4f}  ({s_share:.0f}% of rise)", va="center", ha="left", fontsize=9)
        else:
            s_share=abs(t)/neg_total*100 if neg_total else 0
            ax.text(min(t, within[i], within[i]+share[i])-pad, i,
                    f"net {t:+.4f}  ({s_share:.0f}% of fall)", va="center", ha="right", fontsize=9)

    ax.set_xlim(-xmax*1.95, xmax*1.95)
    ax.set_xlabel(r"Topic contribution to UPS change  $\Delta C_k = \bar{w}_k(s^S_k-s^L_k)+\bar{s}_k(w^S_k-w^L_k)$", fontsize=10.5)
    ax.set_title(cfg["title"], fontsize=12.5, fontweight="bold", pad=12)
    leg=[Patch(facecolor=BLUE, edgecolor="black", label="within-topic sentiment shift  $\\bar{w}_k(s^S_k-s^L_k)$"),
         Patch(facecolor=ORANGE, edgecolor="black", label="composition / topic-share shift  $\\bar{s}_k(w^S_k-w^L_k)$"),
         plt.Line2D([0],[0], marker="D", color="black", markerfacecolor="white",
                    markeredgewidth=1.4, markersize=7, linestyle="None", label=r"net $\Delta C_k$ (= within + composition)")]
    ax.legend(handles=leg, loc="lower right", fontsize=8.6, framealpha=0.95)
    ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.6); ax.set_axisbelow(True)
    fig.text(0.012, 0.02,
             f"\u0394C\u2096 = within-topic sentiment + composition (topic-share).  "
             f"\u03a3 within={sum_within:+.4f}, \u03a3 composition={sum_share:+.4f}, "
             f"net \u0394UPS={net:+.4f} (= \u03a3\u0394C\u2096 exactly).",
             fontsize=8, color="#444444")
    plt.tight_layout(rect=[0,0.05,1,1])
    outp=OUT/f"decomp_{cfg['key']}.png"
    fig.savefig(outp, bbox_inches="tight"); plt.close(fig)
    print(f"OK {outp.name} topics={len(names)} within={sum_within:+.4f} share={sum_share:+.4f} net={net:+.4f}")

if __name__=="__main__":
    for c in CONFIGS: build(c)
