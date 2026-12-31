"""Download English Steam reviews to CSV.

Usage:   python3 pull_steam_review.py APPID [APPID ...]
The app ID is the number in a store URL: store.steampowered.com/app/<APPID>/
Needs:   pip install requests
"""
import csv
import json
import os
import sys
import time

import requests

URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
MAX_PER_GAME = 5000
OUTPUT = "steam_reviews.csv"
FIELDS = ["review_id", "app_id", "review", "recommended", "created", "playtime_min"]


def get_page(app_id, cursor):
    query = {
        "appid": int(app_id),
        "filter": 1,  # 1 = most recent
        "languages": ["english"],
        "purchase_type": 1,  # 1 = all
        "num_per_page": 100,
        "cursor": cursor,
    }
    params = {"input_json": json.dumps(query)}
    for attempt in range(1, 5):
        resp = requests.get(URL, params=params, timeout=30)
        if resp.status_code != 429:
            break
        time.sleep(30 * attempt)  # rate limited: wait, then retry

    is_json = "json" in resp.headers.get("content-type", "")
    if not resp.ok or not is_json:
        sys.exit(f"Steam returned HTTP {resp.status_code}, not review data:\n{resp.text[:300]}")
    return resp.json()["response"]


def fetch(app_id):
    cursor, seen = "*", set()
    while len(seen) < MAX_PER_GAME:
        data = get_page(app_id, cursor)
        new = [r for r in data.get("reviews", []) if r["recommendationid"] not in seen]
        if not new:
            return
        for r in new:
            seen.add(r["recommendationid"])
            if r.get("language") != "english":  # safety net
                continue
            yield {
                "review_id": r["recommendationid"],
                "app_id": app_id,
                "review": r.get("review", ""),
                "recommended": int(r.get("voted_up", False)),
                "created": r.get("timestamp_created"),
                "playtime_min": r.get("author", {}).get("playtime_at_review"),
            }
        if data.get("cursor") in (None, cursor):
            return
        cursor = data["cursor"]
        time.sleep(1)  # be polite to the server


def main(app_ids):
    if not app_ids:
        sys.exit(__doc__)

    saved = set()  # review IDs already in the file
    has_header = os.path.exists(OUTPUT) and os.path.getsize(OUTPUT) > 0
    if has_header:
        with open(OUTPUT, newline="", encoding="utf-8") as f:
            saved = {row["review_id"] for row in csv.DictReader(f)}

    with open(OUTPUT, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not has_header:
            writer.writeheader()
        for app_id in app_ids:
            count = positive = 0
            for row in fetch(app_id):
                if row["review_id"] in saved:
                    continue
                saved.add(row["review_id"])
                writer.writerow(row)
                count += 1
                positive += row["recommended"]
            print(f"{app_id}: {count} new reviews, {positive} recommended")


if __name__ == "__main__":
    main(sys.argv[1:])