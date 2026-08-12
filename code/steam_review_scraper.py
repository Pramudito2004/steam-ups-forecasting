"""
Download Steam reviews secara lokal (dari PC).
Jalankan: python download_reviews.py
Output: steam_reviews_cs2.csv
Upload file CSV ini ke Google Colab.
"""

import requests
import pandas as pd
import time

APP_ID = 730  # Counter-Strike 2
TARGET_REVIEWS = 100

def fetch_steam_reviews(app_id, num_reviews=100):
    url = f"https://store.steampowered.com/appreviews/{app_id}"
    all_reviews = []
    cursor = "*"

    while len(all_reviews) < num_reviews:
        params = {
            "json": 1,
            "language": "english",
            "num_per_page": min(num_reviews - len(all_reviews), 100),
            "purchase_type": "all",
            "filter": "recent",
            "cursor": cursor,
        }

        try:
            response = requests.get(url, params=params, timeout=15)
            data = response.json()
        except Exception as e:
            print(f"❌ Error: {e}")
            break

        if data.get("success") != 1:
            print("❌ API request failed")
            break

        reviews = data.get("reviews", [])
        if not reviews:
            print("⚠️ No more reviews available")
            break

        for rev in reviews:
            all_reviews.append({
                "review_id": rev.get("recommendationid", ""),
                "review_text": rev.get("review", ""),
                "voted_up": rev.get("voted_up", None),
                "votes_up": rev.get("votes_up", 0),
                "playtime_forever": rev.get("author", {}).get("playtime_forever", 0),
                "timestamp_created": rev.get("timestamp_created", 0),
            })

        cursor = data.get("cursor", "")
        if not cursor:
            break

        time.sleep(1)
        print(f"   📥 Fetched {len(all_reviews)}/{num_reviews} reviews...")

    return all_reviews[:num_reviews]


if __name__ == "__main__":
    print(f"📥 Fetching {TARGET_REVIEWS} English reviews for AppID {APP_ID}...")
    reviews = fetch_steam_reviews(APP_ID, TARGET_REVIEWS)

    if reviews:
        df = pd.DataFrame(reviews)
        output_file = "steam_reviews_cs2.csv"
        df.to_csv(output_file, index=False)
        print(f"\n✅ Saved {len(df)} reviews to {output_file}")
        print(f"📊 Columns: {list(df.columns)}")
        print(f"\n💡 Upload '{output_file}' ke Google Colab untuk melanjutkan analisis.")
    else:
        print("❌ Tidak ada review yang berhasil diambil.")
