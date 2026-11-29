"""Time-series view (Lecture 6): review bursts per restaurant.

Idea: coordinated fake reviews often arrive in bursts, many reviews of one
restaurant in a day or two after weeks of quiet. For each restaurant we build a
daily review-count series, compare each day with its trailing 30-day moving
average, and flag days far above it as bursts. We then cluster burst shapes
with DTW to see what kinds of bursts exist.

Usage:
    python src/timeseries.py

Output:
    data/features/timeseries.parquet   one row per review_id with the columns below
    figures/burst_shapes.png           DTW cluster centers of burst shapes
    printed check of the proposal's success test (fake share in vs. out of bursts)

Labels are NOT used to build any feature, only to report the check at the end.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tslearn.clustering import TimeSeriesKMeans
import os

# Where to read/write. Default = YelpZip. The Amazon pipeline sets DATA_DIR=data_amazon.
DATA = os.environ.get("DATA_DIR", "data")
FIG = os.environ.get("FIG_DIR", "figures")

# ---- Settings (change these and rerun to test sensitivity) ----
WINDOW = "30D"       # moving-average window for the "normal" level
MIN_COUNT = 3        # a burst day needs at least this many reviews...
MIN_RATIO = 5.0      # ...and this many times the normal daily rate
BASE_FLOOR = 0.1     # floor on the normal rate so quiet restaurants don't divide by ~0
HALF_WIDTH = 7       # days on each side of a burst day for shape clustering
N_SHAPES = 4         # number of DTW clusters
MAX_SHAPES = 3000    # bursts sampled for DTW (DTW is slow on very large inputs)

Path(f"{DATA}/features").mkdir(parents=True, exist_ok=True)
Path(FIG).mkdir(exist_ok=True)

df = pd.read_parquet(f"{DATA}/processed/reviews.parquet")
df["day"] = df["date"].dt.normalize()

# ---- 1. Daily series per restaurant ----
daily = (df.groupby(["prod_id", "day"])
           .agg(day_count=("review_id", "size"), day_mean_rating=("rating", "mean"))
           .reset_index()
           .sort_values(["prod_id", "day"]))

# Reviews in the previous 30 days, not counting the current day (closed="left")
prev = (daily.set_index("day")
             .groupby("prod_id")["day_count"]
             .rolling(WINDOW, closed="left").sum()
             .fillna(0)
             .reset_index(drop=True))
daily["prev_30d_count"] = prev.values
daily["baseline_rate"] = daily["prev_30d_count"] / 30
daily["burst_ratio"] = daily["day_count"] / np.maximum(daily["baseline_rate"], BASE_FLOOR)
daily["is_burst"] = ((daily["day_count"] >= MIN_COUNT) & (daily["burst_ratio"] >= MIN_RATIO)).astype(int)

print(f"Restaurant-days: {len(daily):,}   burst days: {daily.is_burst.sum():,}")

# ---- 2. Per-review features ----
feat = df[["review_id", "prod_id", "day", "rating", "date"]].merge(
    daily[["prod_id", "day", "day_count", "prev_30d_count", "burst_ratio", "is_burst"]],
    on=["prod_id", "day"], how="left")

# Rating deviation from the restaurant's average of all EARLIER reviews
feat = feat.sort_values(["prod_id", "date", "review_id"])
g = feat.groupby("prod_id")["rating"]
prev_sum = g.cumsum() - feat["rating"]
prev_n = g.cumcount()
feat["prev_mean_rating"] = (prev_sum / prev_n.replace(0, np.nan))
feat["rating_deviation"] = (feat["rating"] - feat["prev_mean_rating"]).fillna(0)
feat["review_order"] = prev_n + 1  # 1 = first review the restaurant ever got

feat = feat.rename(columns={"is_burst": "posted_during_burst", "day_count": "same_day_reviews"})

# ---- 3. DTW clustering of burst shapes ----
bursts = daily[daily.is_burst == 1][["prod_id", "day"]]
if len(bursts) > MAX_SHAPES:
    bursts = bursts.sample(MAX_SHAPES, random_state=0)

lookup = daily.set_index(["prod_id", "day"])["day_count"]
offsets = pd.to_timedelta(np.arange(-HALF_WIDTH, HALF_WIDTH + 1), unit="D")
shapes = []
for prod, day in bursts.itertuples(index=False):
    idx = pd.MultiIndex.from_arrays([[prod] * len(offsets), day + offsets])
    s = lookup.reindex(idx).fillna(0).to_numpy()
    shapes.append(s / s.max())  # scale to 0-1: we compare shape, not size
n_shapes = min(N_SHAPES, len(shapes))
if n_shapes >= 2:
    X = np.array(shapes)[:, :, None]
    km = TimeSeriesKMeans(n_clusters=n_shapes, metric="dtw", max_iter=10, random_state=0, n_jobs=-1)
    labels = km.fit_predict(X)
else:  # too few bursts to cluster (can happen on small datasets)
    print(f"Only {len(shapes)} bursts found; skipping DTW clustering")
    labels = np.zeros(len(shapes), dtype=int)
bursts = bursts.assign(burst_shape=labels)

feat = feat.merge(bursts, on=["prod_id", "day"], how="left")
feat["burst_shape"] = feat["burst_shape"].fillna(-1).astype(int)  # -1 = not a sampled burst

fig, ax = plt.subplots(figsize=(7, 4))
days = np.arange(-HALF_WIDTH, HALF_WIDTH + 1)
greys = ["#000000", "#555555", "#888888", "#bbbbbb"]
for k in range(n_shapes if n_shapes >= 2 else 0):
    n = (labels == k).sum()
    ax.plot(days, km.cluster_centers_[k].ravel(), color=greys[k % 4], lw=2, label=f"Shape {k} ({n} bursts)")
ax.axvline(0, color="#999999", ls=":", lw=1)
ax.set(xlabel="Days from burst day", ylabel="Daily reviews (scaled to peak = 1)",
       title="Burst shapes found by DTW clustering")
ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{FIG}/burst_shapes.png", dpi=150); plt.close()

# ---- 4. Save features ----
cols = ["review_id", "same_day_reviews", "prev_30d_count", "burst_ratio",
        "posted_during_burst", "burst_shape", "rating_deviation", "review_order"]
feat[cols].sort_values("review_id").to_parquet(f"{DATA}/features/timeseries.parquet", index=False)
print(f"Saved {len(feat):,} rows to {DATA}/features/timeseries.parquet")

# ---- 5. Success test from the proposal: fake share in vs. out of bursts ----
check = feat[["review_id", "posted_during_burst", "burst_shape"]].merge(
    df[["review_id", "is_fake"]], on="review_id")
print("\nFake share by burst status (proposal success test):")
print(check.groupby("posted_during_burst").is_fake.agg(reviews="size", fake_share="mean").round(3))
print("\nFake share by burst shape (sampled bursts only):")
print(check[check.burst_shape >= 0].groupby("burst_shape").is_fake.agg(reviews="size", fake_share="mean").round(3))
