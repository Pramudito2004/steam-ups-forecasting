"""
==========================================================================
RUN_ALL.PY – MASTER RUNNER
Pipeline Tugas Akhir: Analisis Sentimen-Topik Berbasis BERT
untuk Prediksi Persepsi Pasar Game (Platform Steam)

Muhamad Pramudito Priambodo – L0122100
Universitas Sebelas Maret, 2026

Cara Menjalankan:
    python run_all.py            # Jalankan semua step
    python run_all.py --step 1   # Hanya step tertentu
    python run_all.py --step 3 4 # Step 3 dan 4 saja

Step Pipeline:
    1 → Analisis Sentimen BERT
    2 → Pemodelan Topik BERTopic
    3 → Integrasi MPS (Market Perception Score)
    4 → Prediksi Prophet
    5 → Visualisasi & Laporan
==========================================================================
"""

import argparse
import subprocess
import sys
import time
import os

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))

STEPS = {
    1: ("01_bert_sentiment.py",    "ANALISIS SENTIMEN BERT"),
    2: ("02_bertopic_modeling.py", "PEMODELAN TOPIK BERTOPIC"),
    3: ("03_mps_integration.py",   "INTEGRASI MPS"),
    4: ("04_prophet_forecast.py",  "PREDIKSI PROPHET"),
    5: ("05_visualization_report.py", "VISUALISASI & LAPORAN"),
}

def run_step(step_id: int):
    script, label = STEPS[step_id]
    script_path   = os.path.join(PIPELINE_DIR, script)

    print("\n" + "╔" + "═" * 68 + "╗")
    print(f"║  STEP {step_id} – {label:<60}║")
    print("╚" + "═" * 68 + "╝")

    t0  = time.time()
    ret = subprocess.run([sys.executable, script_path])
    elapsed = time.time() - t0

    if ret.returncode != 0:
        print(f"\n❌ STEP {step_id} GAGAL (exit code={ret.returncode})")
        return False

    print(f"\n⏱️  Step {step_id} selesai dalam {elapsed/60:.1f} menit.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Master runner pipeline skripsi")
    parser.add_argument(
        "--step", nargs="+", type=int,
        choices=list(STEPS.keys()),
        help="Pilih step yang ingin dijalankan (default: semua)"
    )
    args = parser.parse_args()

    steps_to_run = args.step if args.step else list(STEPS.keys())

    print("\n" + "═" * 70)
    print("  PIPELINE SKRIPSI – BERT Sentiment & Topic Analysis")
    print("  Prediksi Persepsi Pasar Game (Steam)")
    print("  Muhamad Pramudito Priambodo – L0122100 – UNS 2026")
    print("=" * 70)
    print(f"\n  Step yang akan dijalankan : {steps_to_run}\n")

    t_start = time.time()
    for s in steps_to_run:
        ok = run_step(s)
        if not ok:
            print(f"\n⛔ Pipeline dihentikan karena Step {s} gagal.")
            sys.exit(1)

    total = time.time() - t_start
    print("\n" + "═" * 70)
    print(f"  🎉 SEMUA STEP SELESAI! Total waktu: {total/60:.1f} menit")
    print("=" * 70)


if __name__ == "__main__":
    main()
