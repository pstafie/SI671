"""Load YelpZip, join metadata with review text, and save one clean table.

Usage:
    python src/load_yelpzip.py --metadata data/raw/metadata --reviews data/raw/reviewContent

Output: data/processed/reviews.parquet with one row per review:
    review_id, user_id, prod_id, date, rating, review, is_fake, split
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def load(metadata_path, reviews_path):
    meta = pd.read_csv(metadata_path, sep="\t", header=None,
                       names=["user_id", "prod_id", "rating", "label", "date"])
    text = pd.read_csv(reviews_path, sep="\t", header=None,
                       names=["user_id", "prod_id", "date", "review"],
                       quoting=3, dtype={"review": str})  # quoting=3: reviews contain stray quotes

    # A reviewer can review the same product twice on one day; keep one row per key in each file
    key = ["user_id", "prod_id", "date"]
    meta = meta.drop_duplicates(key)
    text = text.drop_duplicates(key)
    df = meta.merge(text, on=key, how="inner")

    # YelpZip labels: -1 = filtered by Yelp (fake), 1 = recommended (real)
    labels = set(df["label"].unique())
    if not labels <= {-1, 1}:
        raise ValueError(f"Unexpected label values {labels}; check the label encoding")
    df["is_fake"] = (df["label"] == -1).astype(int)

    df["date"] = pd.to_datetime(df["date"])
    df["review"] = df["review"].fillna("")
    df = df.drop(columns="label").sort_values("date").reset_index(drop=True)
    df.insert(0, "review_id", np.arange(len(df)))
    return df


def add_split(df, test_size=0.2, seed=42):
    """Split by reviewer so no reviewer appears in both train and test.

    Several features describe the reviewer (groups, trust score), so a random
    split would leak a reviewer's identity from train into test.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, _ = next(gss.split(df, groups=df["user_id"]))
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--out", default="data/processed/reviews.parquet")
    args = ap.parse_args()

    df = add_split(load(args.metadata, args.reviews))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)

    print(f"Saved {len(df):,} reviews to {args.out}")
    print(f"Reviewers: {df.user_id.nunique():,}   Products: {df.prod_id.nunique():,}")
    print(f"Fake share: {df.is_fake.mean():.2%}   (expect about 13%)")
    print(f"Dates: {df.date.min().date()} to {df.date.max().date()}")
    print(df.groupby("split").is_fake.agg(["size", "mean"]).rename(columns={"size": "reviews", "mean": "fake_share"}))


if __name__ == "__main__":
    main()
