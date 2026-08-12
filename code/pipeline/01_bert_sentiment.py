"""
==========================================================================
STEP 1 – ANALISIS SENTIMEN BERT
Pipeline Tugas Akhir: Analisis Sentimen-Topik Berbasis BERT
untuk Prediksi Persepsi Pasar Game (Platform Steam)

Model  : nlptown/bert-base-multilingual-uncased-sentiment
Input  : Sampled Data/<Genre>/<game>_sampled.csv  (kolom: review_clean)
Output : Sentiment Results/<Genre>/<game>_sentiment.csv
==========================================================================

Pemetaan label sentimen (sesuai proposal Tabel 3.11):
  1-star → Very Negative  (skor numerik MPS = 1)
  2-star → Negative       (skor numerik MPS = 2)
  3-star → Neutral        (skor numerik MPS = 3)
  4-star → Positive       (skor numerik MPS = 4)
  5-star → Very Positive  (skor numerik MPS = 5)
"""

import os
import glob
import pandas as pd
import torch
from transformers import pipeline
from tqdm.auto import tqdm

# ──────────────────────────────────────────────
#  KONFIGURASI PATH
# ──────────────────────────────────────────────
BASE      = r"d:\Semester 6\Bismillah Skripsi"
SAMPLE_DIR = os.path.join(BASE, "Sampled Data")
OUT_DIR    = os.path.join(BASE, "Sentiment Results")
os.makedirs(OUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────
#  PEMETAAN LABEL SENTIMEN (Tabel 3.11 Proposal)
# ──────────────────────────────────────────────
STAR_TO_LABEL = {
    1: "Very Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Very Positive",
}
STAR_TO_MPS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

def parse_star(label_str: str) -> int:
    """Mengekstrak angka bintang dari label HuggingFace, mis. '4 stars' → 4."""
    return int(label_str.split()[0])

# ──────────────────────────────────────────────
#  INISIALISASI MODEL
# ──────────────────────────────────────────────
print("=" * 70)
print("  STEP 1 – ANALISIS SENTIMEN BERT")
print("  Model : nlptown/bert-base-multilingual-uncased-sentiment")
print("=" * 70)

device = 0 if torch.cuda.is_available() else -1
if device == 0:
    print(f"✅ GPU Aktif : {torch.cuda.get_device_name(0)}")
else:
    print("⚠️  GPU tidak ditemukan – memakai CPU (lebih lambat)")

print("\nMemuat model BERT …")
analyzer = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    tokenizer="nlptown/bert-base-multilingual-uncased-sentiment",
    device=device,
    truncation=True,
    max_length=512,
)
print("✅ Model siap.\n")

# ──────────────────────────────────────────────
#  PROSES PER-GAME
# ──────────────────────────────────────────────
files = sorted(glob.glob(os.path.join(SAMPLE_DIR, "**", "*_sampled.csv"), recursive=True))
print(f"Ditemukan {len(files)} file CSV.\n")

BATCH_SIZE = 128  # Sesuaikan dengan VRAM GPU (128 pas untuk RTX 3060)

for fpath in files:
    game  = os.path.basename(fpath).replace("_sampled.csv", "")
    genre = os.path.basename(os.path.dirname(fpath))

    out_genre_dir = os.path.join(OUT_DIR, genre)
    os.makedirs(out_genre_dir, exist_ok=True)
    out_fp = os.path.join(out_genre_dir, f"{game}_sentiment.csv")

    if os.path.exists(out_fp):
        print(f"⏩ [SKIP] {genre}/{game} sudah selesai sebelumnya.")
        continue

    print(f"\n🚀 Memproses : {genre} / {game}")
    df = pd.read_csv(fpath, low_memory=False)

    # Pastikan kolom datetime tersedia dan dalam format datetime
    df["datetime"] = pd.to_datetime(df["datetime"], dayfirst=False, errors="coerce")

    texts = df["review_clean"].fillna("").astype(str).tolist()

    # ── Inferensi BERT ──
    results = []
    for res in tqdm(
        analyzer(texts, batch_size=BATCH_SIZE),
        total=len(texts),
        desc=f"   [{game}]",
        unit="ulasan",
    ):
        results.append(res)

    # ── Tambahkan kolom hasil ──
    df["bert_star"]      = [parse_star(r["label"]) for r in results]
    df["bert_score"]     = [round(r["score"], 4) for r in results]           # confidence score 0–1
    df["sentiment"]      = df["bert_star"].map(STAR_TO_LABEL)
    df["sentiment_score"] = df["bert_star"].map(STAR_TO_MPS)                 # skor numerik 1–5

    # ── Validasi terhadap voted_up (Tabel 3.13 Proposal) ──
    # voted_up=True  → Positive  (bert_star ≥ 3)
    # voted_up=False → Negative  (bert_star ≤ 2)
    # Neutral (bert_star=3) tidak secara eksplisit masuk salah satu sisi
    def validate(row):
        if row["bert_star"] >= 4:
            return "Positive"
        elif row["bert_star"] <= 2:
            return "Negative"
        else:
            return "Neutral"

    df["bert_class"]   = df.apply(validate, axis=1)
    df["voted_class"]  = df["voted_up"].map({True: "Positive", False: "Negative"})
    df["match"]        = df["bert_class"] == df["voted_class"]

    agreement = df["match"].mean() * 100
    print(f"   Agreement Rate (BERT vs voted_up) : {agreement:.2f}%")

    df.to_csv(out_fp, index=False, encoding="utf-8-sig")
    print(f"   ✅ Tersimpan → {out_fp}")

print("\n" + "=" * 70)
print("  🎉 STEP 1 SELESAI – Semua file sentimen sudah tersimpan!")
print("=" * 70)
