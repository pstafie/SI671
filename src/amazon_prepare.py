"""Convert Amazon Reviews 2023 (one category) into the project's review table.

Reads the raw JSON-lines file line by line (so the full file never sits in
memory) and keeps a reproducible SAMPLE of products: a product is kept if a hash
of its ID falls in the first SAMPLE_PCT of 100 buckets. Keeping whole products
(not random reviews) preserves each product's review time series and every
co-review between reviewers within the kept products.

Usage:
    python src/amazon_prepare.py --input data_amazon/raw/Video_Games.jsonl.gz

Output (same columns as data/processed/reviews.parquet, so the view scripts run unchanged):
    data_amazon/processed/reviews.parquet   review_id, user_id, prod_id, rating, date, review, is_fake (=0, unknown), split (="amazon")
    data_amazon/processed/amazon_extra.parquet   title, text, verified_purchase, helpful_vote, product id (for labeling)
"""
import argparse
import gzip
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True, help="Video_Games.jsonl or Video_Games.jsonl.gz")
ap.add_argument("--sample-pct", type=int, default=15, help="percent of products to keep (default 15)")
ap.add_argument("--out", default="data_amazon/processed")
args = ap.parse_args()

TAGS = re.compile(r"<[^>]+>")
opener = gzip.open if args.input.endswith(".gz") else open
rows, seen = [], 0
with opener(args.input, "rt", encoding="utf8") as f:
    for line in f:
        seen += 1
        r = json.loads(line)
        prod = r.get("parent_asin") or r["asin"]
        if zlib.crc32(prod.encode()) % 100 >= args.sample_pct:
            continue
        title = TAGS.sub(" ", r.get("title") or "").strip()
        text = TAGS.sub(" ", r.get("text") or "").strip()
        rows.append((r["user_id"], prod, float(r["rating"]), int(r["timestamp"]), title, text,
                     bool(r.get("verified_purchase", False)), int(r.get("helpful_vote", 0))))
        if seen % 1_000_000 == 0:
            print(f"  read {seen:,} lines, kept {len(rows):,}")

df = pd.DataFrame(rows, columns=["user_key", "prod_key", "rating", "timestamp", "title", "text",
                                 "verified_purchase", "helpful_vote"])
del rows
df = df.drop_duplicates(["user_key", "prod_key", "timestamp"])
df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
# Title + text: Amazon titles often carry the main claim ("Best game ever!!!")
df["review"] = (df["title"] + ". " + df["text"]).str.strip(". ")

# Integer IDs (like YelpZip) keep memory low in the graph steps
df["user_id"] = pd.factorize(df["user_key"])[0]
df["prod_id"] = pd.factorize(df["prod_key"])[0]
df = df.sort_values("date", kind="stable").reset_index(drop=True)
df.insert(0, "review_id", np.arange(len(df)))
df["is_fake"] = 0          # unknown on Amazon; placeholder so the view scripts run unchanged
df["split"] = "amazon"

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
df[["review_id", "user_id", "prod_id", "date", "rating", "review", "is_fake", "split"]].to_parquet(
    out / "reviews.parquet", index=False)
df[["review_id", "prod_key", "user_key", "title", "text", "verified_purchase", "helpful_vote"]].to_parquet(
    out / "amazon_extra.parquet", index=False)

n_rev = df.groupby("user_id").size()
print(f"\nRead {seen:,} reviews; kept {len(df):,} ({args.sample_pct}% of products)")
print(f"Reviewers: {df.user_id.nunique():,}   Products: {df.prod_id.nunique():,}")
print(f"Dates: {df.date.min().date()} to {df.date.max().date()}")
print(f"Reviewers with only 1 review here: {(n_rev == 1).mean():.1%}   (YelpZip: 65%)")
print(f"Verified purchases: {df.verified_purchase.mean():.1%}   5-star share: {(df.rating == 5).mean():.1%}")
