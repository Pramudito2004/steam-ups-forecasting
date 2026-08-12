"""
==========================================================================
STEP 3 – INTEGRASI SENTIMEN-TOPIK & MARKET PERCEPTION SCORE (MPS)
Pipeline Tugas Akhir: Analisis Sentimen-Topik Berbasis BERT
untuk Prediksi Persepsi Pasar Game (Platform Steam)

Input  : Topic Results/<Genre>/<game>_topics.csv
         (kolom: datetime, sentiment_score, topic_id)
Output : MPS Results/<Genre>/<game>_mps_weekly.csv
         MPS Results/<Genre>/<game>_sentiment_topic_matrix.csv

Logika MPS (sesuai proposal):
  sentiment_score : Very Negative=1, Negative=2, Neutral=3,
                    Positive=4, Very Positive=5
  MPS(game, periode) = Σ (avg_sentiment_topik × bobot_topik)
  Bobot topik = proporsi jumlah ulasan topik tsb dalam periode itu.

Kategori MPS (Tabel 3.20 proposal):
  MPS < 2.5         → Negative
  2.5 ≤ MPS ≤ 3.5   → Neutral
  MPS > 3.5         → Positive
==========================================================================
"""

import os
import glob
import pandas as pd
import numpy as np

# ──────────────────────────────────────────────
#  KONFIGURASI PATH
# ──────────────────────────────────────────────
BASE      = r"d:\Semester 6\Bismillah Skripsi"
TOPIC_DIR = os.path.join(BASE, "Topic Results")
OUT_DIR   = os.path.join(BASE, "MPS Results")
os.makedirs(OUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────
#  KATEGORISASI MPS (Tabel 3.20)
# ──────────────────────────────────────────────
def categorize_mps(mps_val: float) -> str:
    if mps_val < 2.5:
        return "Negative"
    elif mps_val <= 3.5:
        return "Neutral"
    else:
        return "Positive"

# ──────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────
print("=" * 70)
print("  STEP 3 – INTEGRASI SENTIMEN-TOPIK & MARKET PERCEPTION SCORE")
print("=" * 70)

files = sorted(glob.glob(os.path.join(TOPIC_DIR, "**", "*_topics.csv"), recursive=True))
print(f"Ditemukan {len(files)} file topik.\n")

all_games_summary = []   # untuk ringkasan multi-game nanti

for fpath in files:
    game_file = os.path.basename(fpath).replace("_topics.csv", "")
    genre     = os.path.basename(os.path.dirname(fpath))

    out_genre_dir = os.path.join(OUT_DIR, genre)
    os.makedirs(out_genre_dir, exist_ok=True)

    out_mps_fp    = os.path.join(out_genre_dir, f"{game_file}_mps_weekly.csv")
    out_matrix_fp = os.path.join(out_genre_dir, f"{game_file}_sentiment_topic_matrix.csv")

    if os.path.exists(out_mps_fp):
        print(f"⏩ [SKIP] {genre}/{game_file} sudah selesai sebelumnya.")
        # tetap baca untuk summary
        mps_df = pd.read_csv(out_mps_fp)
        all_games_summary.append({
            "genre": genre,
            "game": game_file,
            "mean_mps": round(mps_df["mps"].mean(), 4),
            "mps_category": categorize_mps(mps_df["mps"].mean()),
        })
        continue

    print(f"\n🚀 Memproses : {genre} / {game_file}")
    df = pd.read_csv(fpath, low_memory=False)
    df["datetime"] = pd.to_datetime(df["datetime"], dayfirst=False, errors="coerce")
    df = df.dropna(subset=["datetime", "sentiment_score"])

    # Buang outlier topik (-1 = tidak masuk klaster manapun)
    df_valid = df[df["topic_id"] != -1].copy()
    print(f"   Total ulasan : {len(df):,} | Valid (bukan outlier) : {len(df_valid):,}")

    # ── Matriks Sentimen-Topik (Tabel 3.19 Proposal) ──
    matrix = (
        df_valid
        .groupby("topic_id")
        .agg(
            total_reviews   = ("sentiment_score", "count"),
            avg_sentiment   = ("sentiment_score", "mean"),
            pct_positive    = ("sentiment_score", lambda x: (x >= 4).mean() * 100),
            pct_neutral     = ("sentiment_score", lambda x: (x == 3).mean() * 100),
            pct_negative    = ("sentiment_score", lambda x: (x <= 2).mean() * 100),
        )
        .reset_index()
    )
    matrix["avg_sentiment"] = matrix["avg_sentiment"].round(4)
    matrix["pct_positive"]  = matrix["pct_positive"].round(2)
    matrix["pct_neutral"]   = matrix["pct_neutral"].round(2)
    matrix["pct_negative"]  = matrix["pct_negative"].round(2)
    matrix.to_csv(out_matrix_fp, index=False, encoding="utf-8-sig")
    print(f"   ✅ Matriks Sentimen-Topik → {out_matrix_fp}")

    # ── Market Perception Score per Minggu ──
    df_valid["week"] = df_valid["datetime"].dt.to_period("W").dt.start_time

    weekly_mps_rows = []
    for week, grp in df_valid.groupby("week"):
        total_week = len(grp)
        # Rata-rata tertimbang (bobot = proporsi ulasan per topik)
        topic_grp = grp.groupby("topic_id").agg(
            n    = ("sentiment_score", "count"),
            avg  = ("sentiment_score", "mean"),
        ).reset_index()
        topic_grp["weight"] = topic_grp["n"] / total_week
        mps = (topic_grp["avg"] * topic_grp["weight"]).sum()
        weekly_mps_rows.append({
            "week"         : week,
            "n_reviews"    : total_week,
            "mps"          : round(mps, 4),
            "mps_category" : categorize_mps(mps),
        })

    mps_df = pd.DataFrame(weekly_mps_rows).sort_values("week").reset_index(drop=True)
    mps_df["game"]  = game_file
    mps_df["genre"] = genre

    mps_df.to_csv(out_mps_fp, index=False, encoding="utf-8-sig")
    print(f"   ✅ MPS Mingguan → {out_mps_fp}")
    print(f"   MPS rata-rata : {mps_df['mps'].mean():.4f} ({categorize_mps(mps_df['mps'].mean())})")

    all_games_summary.append({
        "genre"       : genre,
        "game"        : game_file,
        "mean_mps"    : round(mps_df["mps"].mean(), 4),
        "mps_category": categorize_mps(mps_df["mps"].mean()),
    })

# ── Ringkasan semua game ──
if all_games_summary:
    summary_df = pd.DataFrame(all_games_summary)
    summary_fp = os.path.join(OUT_DIR, "all_games_mps_summary.csv")
    summary_df.to_csv(summary_fp, index=False, encoding="utf-8-sig")
    print(f"\n   ✅ Ringkasan semua game → {summary_fp}")
    print(summary_df.to_string(index=False))

print("\n" + "=" * 70)
print("  🎉 STEP 3 SELESAI – MPS dan matriks sentimen-topik tersimpan!")
print("=" * 70)
