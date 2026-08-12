"""
==========================================================================
STEP 2 – PEMODELAN TOPIK BERTOPIC
Pipeline Tugas Akhir: Analisis Sentimen-Topik Berbasis BERT
untuk Prediksi Persepsi Pasar Game (Platform Steam)

Input  : Sentiment Results/<Genre>/<game>_sentiment.csv
Output : Topic Results/<Genre>/<game>_topics.csv
         Topic Results/<Genre>/<game>_topic_info.csv
         Topic Results/<Genre>/<game>_topic_over_time.csv  (opsional)

Konfigurasi BERTopic (sesuai proposal Tabel 3.14 – 3.17):
  Embedding  : all-MiniLM-L6-v2  (384-dim)
  UMAP       : n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine'
  HDBSCAN    : min_cluster_size=50, min_samples=10, metric='euclidean'
  Vectorizer : CountVectorizer(ngram_range=(1,2), min_df=5, stopwords English)
==========================================================================
"""

import os
import glob
import pandas as pd
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from bertopic import BERTopic

# ──────────────────────────────────────────────
#  KONFIGURASI PATH
# ──────────────────────────────────────────────
BASE        = r"d:\Semester 6\Bismillah Skripsi"
SENT_DIR    = os.path.join(BASE, "Sentiment Results")
OUT_DIR     = os.path.join(BASE, "Topic Results")
os.makedirs(OUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────
#  KONFIGURASI PARAMETER (Proposal Tabel 3.14–3.17)
# ──────────────────────────────────────────────
UMAP_PARAMS = dict(
    n_neighbors   = 15,
    n_components  = 5,
    min_dist      = 0.0,
    metric        = "cosine",
    random_state  = 42,
)

HDBSCAN_PARAMS = dict(
    min_cluster_size = 50,
    min_samples      = 10,
    metric           = "euclidean",
    cluster_selection_method = "eom",
    prediction_data  = True,
)

VECTORIZER_PARAMS = dict(
    ngram_range = (1, 2),
    min_df      = 5,
    stop_words  = "english",
)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ──────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────
print("=" * 70)
print("  STEP 2 – PEMODELAN TOPIK BERTOPIC")
print(f"  Embedding : {EMBEDDING_MODEL_NAME}")
print("=" * 70)

# Muat embedding model sekali saja (hemat waktu)
print("\nMemuat Sentence-BERT embedding model …")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
print("✅ Model embedding siap.\n")

files = sorted(glob.glob(os.path.join(SENT_DIR, "**", "*_sentiment.csv"), recursive=True))
print(f"Ditemukan {len(files)} file sentimen.\n")

for fpath in files:
    game_file = os.path.basename(fpath).replace("_sentiment.csv", "")
    genre     = os.path.basename(os.path.dirname(fpath))

    out_genre_dir = os.path.join(OUT_DIR, genre)
    os.makedirs(out_genre_dir, exist_ok=True)

    out_topics_fp    = os.path.join(out_genre_dir, f"{game_file}_topics.csv")
    out_info_fp      = os.path.join(out_genre_dir, f"{game_file}_topic_info.csv")
    out_overtime_fp  = os.path.join(out_genre_dir, f"{game_file}_topic_over_time.csv")

    if os.path.exists(out_topics_fp):
        print(f"⏩ [SKIP] {genre}/{game_file} sudah selesai sebelumnya.")
        continue

    print(f"\n🚀 Memproses : {genre} / {game_file}")
    df = pd.read_csv(fpath, low_memory=False)
    df["datetime"] = pd.to_datetime(df["datetime"], dayfirst=False, errors="coerce")
    df = df.dropna(subset=["review_clean"])
    df["review_clean"] = df["review_clean"].astype(str)

    docs = df["review_clean"].tolist()
    print(f"   Jumlah dokumen : {len(docs):,}")

    # ── Build BERTopic ──
    umap_model     = UMAP(**UMAP_PARAMS)
    hdbscan_model  = HDBSCAN(**HDBSCAN_PARAMS)
    vectorizer     = CountVectorizer(**VECTORIZER_PARAMS)

    topic_model = BERTopic(
        embedding_model        = embedding_model,
        umap_model             = umap_model,
        hdbscan_model          = hdbscan_model,
        vectorizer_model       = vectorizer,
        calculate_probabilities= False,
        verbose                = True,
    )

    # ── Fit ──
    print("   Fitting BERTopic …")
    topics, _ = topic_model.fit_transform(docs)

    df["topic_id"] = topics

    # ── Topic Info (daftar topik + kata kunci) ──
    topic_info = topic_model.get_topic_info()
    print(f"   Topik terbentuk : {len(topic_info) - 1} (tidak termasuk outlier -1)")

    # ── Topic Over Time (analisis tren temporal) ──
    if df["datetime"].notna().sum() > 0:
        print("   Menghitung Topics Over Time …")
        timestamps = df["datetime"].dt.to_pydatetime().tolist()
        topics_over_time = topic_model.topics_over_time(docs, timestamps, nr_bins=12)
        topics_over_time.to_csv(out_overtime_fp, index=False, encoding="utf-8-sig")
        print(f"   ✅ Topics Over Time → {out_overtime_fp}")

    # ── Simpan ──
    df.to_csv(out_topics_fp, index=False, encoding="utf-8-sig")
    topic_info.to_csv(out_info_fp, index=False, encoding="utf-8-sig")

    print(f"   ✅ Topics      → {out_topics_fp}")
    print(f"   ✅ Topic Info  → {out_info_fp}")

print("\n" + "=" * 70)
print("  🎉 STEP 2 SELESAI – Semua model topik sudah tersimpan!")
print("=" * 70)
