"""
==========================================================================
STEP 5 – VISUALISASI & LAPORAN AKHIR
Pipeline Tugas Akhir: Analisis Sentimen-Topik Berbasis BERT
untuk Prediksi Persepsi Pasar Game (Platform Steam)

Input  : MPS Results / Forecast Results / Topic Results
Output : Visualizations/<game>_*.png
         Final Report/summary_report.csv

Grafik yang dihasilkan per game:
  1. Distribusi sentimen (pie chart)
  2. Top-10 topik (horizontal bar)
  3. Matriks sentimen per topik (heatmap)
  4. Tren MPS mingguan + prediksi Prophet (line chart)
==========================================================================
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (aman di server/Windows)
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
#  KONFIGURASI WARNA & STYLE
# ──────────────────────────────────────────────
PALETTE = {
    "Very Negative": "#d62728",
    "Negative"     : "#ff7f0e",
    "Neutral"      : "#aec7e8",
    "Positive"     : "#2ca02c",
    "Very Positive": "#1f77b4",
}
CATEGORY_COLOR = {"Negative": "#d62728", "Neutral": "#f5c518", "Positive": "#2ca02c"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size"  : 11,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "figure.dpi" : 150,
})

# ──────────────────────────────────────────────
#  KONFIGURASI PATH
# ──────────────────────────────────────────────
BASE          = r"d:\Semester 6\Bismillah Skripsi"
SENT_DIR      = os.path.join(BASE, "Sentiment Results")
TOPIC_DIR     = os.path.join(BASE, "Topic Results")
MPS_DIR       = os.path.join(BASE, "MPS Results")
FORECAST_DIR  = os.path.join(BASE, "Forecast Results")
VIZ_DIR       = os.path.join(BASE, "Visualizations")
REPORT_DIR    = os.path.join(BASE, "Final Report")
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ──────────────────────────────────────────────
#  HELPER: JUDUL CANTIK
# ──────────────────────────────────────────────
def clean_game_name(name: str) -> str:
    return name.replace("_", " ").title()

# ──────────────────────────────────────────────
#  KUMPULKAN SEMUA GAME
# ──────────────────────────────────────────────
sentiment_files = sorted(glob.glob(os.path.join(SENT_DIR, "**", "*_sentiment.csv"), recursive=True))
print("=" * 70)
print("  STEP 5 – VISUALISASI & LAPORAN AKHIR")
print("=" * 70)
print(f"Ditemukan {len(sentiment_files)} game untuk divisualisasi.\n")

all_report_rows = []

for sent_fp in sentiment_files:
    game_file  = os.path.basename(sent_fp).replace("_sentiment.csv", "")
    genre      = os.path.basename(os.path.dirname(sent_fp))
    game_label = clean_game_name(game_file)

    print(f"\n📊 Memvisualisasi : {genre} / {game_label}")

    out_viz_dir = os.path.join(VIZ_DIR, genre)
    os.makedirs(out_viz_dir, exist_ok=True)

    # ──────────────────────────────────────────
    # GRAFIK 1 – Distribusi Sentimen (Pie Chart)
    # ──────────────────────────────────────────
    print("   1. Distribusi sentimen …")
    sent_df = pd.read_csv(sent_fp, low_memory=False)
    order = ["Very Negative", "Negative", "Neutral", "Positive", "Very Positive"]
    counts = sent_df["sentiment"].value_counts().reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=counts.index,
        colors=[PALETTE[s] for s in counts.index],
        autopct=lambda p: f"{p:.1f}%" if p > 1 else "",
        startangle=140,
        pctdistance=0.80,
        wedgeprops=dict(linewidth=0.5, edgecolor="white"),
    )
    for at in autotexts:
        at.set_fontsize(9)
    ax.set_title(f"Distribusi Sentimen\n{game_label}  ({genre})", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    pie_fp = os.path.join(out_viz_dir, f"{game_file}_1_sentiment_pie.png")
    plt.savefig(pie_fp, bbox_inches="tight")
    plt.close()
    print(f"      → {pie_fp}")

    # ──────────────────────────────────────────
    # GRAFIK 2 – Top-10 Topik (Horizontal Bar)
    # ──────────────────────────────────────────
    topic_fp = os.path.join(TOPIC_DIR, genre, f"{game_file}_topic_info.csv")
    if os.path.exists(topic_fp):
        print("   2. Top-10 topik …")
        ti = pd.read_csv(topic_fp)
        ti = ti[ti["Topic"] != -1].sort_values("Count", ascending=False).head(10)

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.barh(
            ti["Name"].str[:60],
            ti["Count"],
            color="#4c8be2",
            edgecolor="white",
            linewidth=0.5,
        )
        ax.bar_label(bars, fmt="%d", padding=4, fontsize=9)
        ax.set_xlabel("Jumlah Ulasan")
        ax.set_title(f"Top-10 Topik Populer\n{game_label}  ({genre})", fontsize=13, fontweight="bold")
        ax.invert_yaxis()
        plt.tight_layout()
        top_fp = os.path.join(out_viz_dir, f"{game_file}_2_top_topics.png")
        plt.savefig(top_fp, bbox_inches="tight")
        plt.close()
        print(f"      → {top_fp}")

    # ──────────────────────────────────────────
    # GRAFIK 3 – Heatmap Sentimen per Topik
    # ──────────────────────────────────────────
    matrix_fp = os.path.join(MPS_DIR, genre, f"{game_file}_sentiment_topic_matrix.csv")
    if os.path.exists(matrix_fp):
        print("   3. Heatmap sentimen-topik …")
        mat = pd.read_csv(matrix_fp).sort_values("total_reviews", ascending=False).head(15)

        if len(mat) > 0:
            topic_info_fp = os.path.join(TOPIC_DIR, genre, f"{game_file}_topic_info.csv")
            if os.path.exists(topic_info_fp):
                ti_map = pd.read_csv(topic_info_fp)[["Topic", "Name"]].set_index("Topic")["Name"].to_dict()
                mat["topic_label"] = mat["topic_id"].map(ti_map).fillna(mat["topic_id"].astype(str))
            else:
                mat["topic_label"] = "Topik " + mat["topic_id"].astype(str)
            mat["topic_label"] = mat["topic_label"].str[:45]

            heat_data = mat[["pct_negative", "pct_neutral", "pct_positive"]].values
            fig, ax = plt.subplots(figsize=(8, max(4, len(mat) * 0.45)))
            im = ax.imshow(heat_data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
            plt.colorbar(im, ax=ax, label="Persentase (%)")
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["Negatif", "Netral", "Positif"])
            ax.set_yticks(range(len(mat)))
            ax.set_yticklabels(mat["topic_label"], fontsize=8)
            ax.set_title(f"Heatmap Distribusi Sentimen per Topik\n{game_label}  ({genre})",
                         fontsize=12, fontweight="bold")
            for i in range(len(mat)):
                for j in range(3):
                    ax.text(j, i, f"{heat_data[i,j]:.0f}%", ha="center", va="center",
                            fontsize=7, color="black")
            plt.tight_layout()
            heat_fp = os.path.join(out_viz_dir, f"{game_file}_3_heatmap.png")
            plt.savefig(heat_fp, bbox_inches="tight")
            plt.close()
            print(f"      → {heat_fp}")

    # ──────────────────────────────────────────
    # GRAFIK 4 – Tren MPS + Prediksi Prophet
    # ──────────────────────────────────────────
    mps_fp      = os.path.join(MPS_DIR, genre, f"{game_file}_mps_weekly.csv")
    forecast_fp = os.path.join(FORECAST_DIR, genre, f"{game_file}_forecast.csv")

    if os.path.exists(mps_fp):
        print("   4. Tren MPS + prediksi …")
        mps = pd.read_csv(mps_fp)
        mps["week"] = pd.to_datetime(mps["week"])

        fig, ax = plt.subplots(figsize=(12, 5))

        # Actual MPS
        ax.plot(mps["week"], mps["mps"], marker="o", ms=4, lw=2,
                color="#2c7bb6", label="MPS Aktual")

        # Warna latar berdasarkan kategori MPS
        ax.axhspan(3.5, 5.2, color="#d4efdf", alpha=0.3, label="Zona Positif")
        ax.axhspan(2.5, 3.5, color="#fef9e7", alpha=0.4, label="Zona Netral")
        ax.axhspan(0.8, 2.5, color="#fadbd8", alpha=0.3, label="Zona Negatif")

        # Prediksi Prophet
        if os.path.exists(forecast_fp):
            fc = pd.read_csv(forecast_fp)
            fc["ds"] = pd.to_datetime(fc["ds"])
            fc_future = fc[fc["source"] == "forecast"]
            if not fc_future.empty:
                ax.plot(fc_future["ds"], fc_future["yhat"],
                        marker="D", ms=5, lw=2, ls="--",
                        color="#e74c3c", label="Prediksi Prophet")
                ax.fill_between(fc_future["ds"],
                                fc_future["yhat_lower"], fc_future["yhat_upper"],
                                alpha=0.2, color="#e74c3c", label="Interval Kepercayaan 80%")

        ax.set_ylim(0.8, 5.2)
        ax.set_yticks([1, 2, 2.5, 3, 3.5, 4, 5])
        ax.set_yticklabels(["1\n(Very Neg)", "2\n(Neg)", "2.5", "3\n(Netral)",
                             "3.5", "4\n(Pos)", "5\n(Very Pos)"])
        ax.set_xlabel("Minggu")
        ax.set_ylabel("Market Perception Score (MPS)")
        ax.set_title(f"Tren MPS Mingguan + Prediksi\n{game_label}  ({genre})",
                     fontsize=13, fontweight="bold")
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        trend_fp = os.path.join(out_viz_dir, f"{game_file}_4_mps_trend.png")
        plt.savefig(trend_fp, bbox_inches="tight")
        plt.close()
        print(f"      → {trend_fp}")

        # Kumpulkan ringkasan
        current_mps  = mps["mps"].iloc[-1]
        current_cat  = mps["mps_category"].iloc[-1]
        eval_fp      = os.path.join(FORECAST_DIR, genre, f"{game_file}_evaluation.csv")
        mae_val, rmse_val = None, None
        if os.path.exists(eval_fp):
            ev = pd.read_csv(eval_fp)
            mae_val  = ev["MAE"].values[0] if "MAE" in ev.columns else None
            rmse_val = ev["RMSE"].values[0] if "RMSE" in ev.columns else None

        all_report_rows.append({
            "genre"          : genre,
            "game"           : game_label,
            "total_reviews"  : len(sent_df),
            "current_mps"    : round(current_mps, 4),
            "mps_category"   : current_cat,
            "pct_positive"   : round((sent_df["sentiment"].isin(["Positive","Very Positive"])).mean() * 100, 2),
            "pct_neutral"    : round((sent_df["sentiment"] == "Neutral").mean() * 100, 2),
            "pct_negative"   : round((sent_df["sentiment"].isin(["Negative","Very Negative"])).mean() * 100, 2),
            "MAE"            : mae_val,
            "RMSE"           : rmse_val,
        })

    print(f"   ✅ Semua grafik {game_label} tersimpan.")

# ──────────────────────────────────────────────
#  LAPORAN AKHIR
# ──────────────────────────────────────────────
if all_report_rows:
    report_df = pd.DataFrame(all_report_rows)
    report_fp = os.path.join(REPORT_DIR, "final_summary_report.csv")
    report_df.to_csv(report_fp, index=False, encoding="utf-8-sig")
    print(f"\n{'='*70}")
    print("  LAPORAN RINGKASAN AKHIR SEMUA GAME")
    print(f"{'='*70}")
    print(report_df.to_string(index=False))
    print(f"\n   ✅ Laporan tersimpan → {report_fp}")

print("\n" + "=" * 70)
print("  🎉 STEP 5 SELESAI – Semua visualisasi dan laporan tersimpan!")
print("=" * 70)
