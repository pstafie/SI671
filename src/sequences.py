"""Sequences view (Lecture 5): near-duplicate review text.

Idea: fake reviews are often copied or lightly edited from a template, so the
same text shows up under different accounts or restaurants. We:
  1. turn each review into a set of word 3-gram SHINGLES (L5),
  2. compare shingle sets with JACCARD similarity (L5),
  3. use MinHash + LSH only to find candidate pairs fast (the L5 slide's
     "can be further speeded up" note); comparing all 608K x 608K pairs
     directly would take far too long,
  4. measure how close each matched pair is with normalized EDIT DISTANCE (L5).

MinHash and LSH are written with NumPy (not datasketch objects) so the whole
dataset fits in a laptop's memory.

Usage:
    python src/sequences.py

Output:
    data/features/sequences.parquet              one row per review_id
    data/features/near_duplicate_pairs.parquet   every matched pair (for case studies / demo)
    printed check of the proposal's success test

Labels are NOT used to build any feature, only to report the check at the end.
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
import os

# Where to read/write. Default = YelpZip. The Amazon pipeline sets DATA_DIR=data_amazon.
DATA = os.environ.get("DATA_DIR", "data")
FIG = os.environ.get("FIG_DIR", "figures")

# ---- Settings ----
K = 3                 # words per shingle
MIN_SHINGLES = 8      # skip very short reviews ("Great food!") that match everything
BANDS, ROWS = 16, 4   # LSH: 16 bands x 4 rows = 64 MinHash values; catches pairs with Jaccard ~0.5+
JACCARD_CUTOFF = 0.5  # a pair counts as near-duplicate at this exact Jaccard or higher
MAX_BUCKET = 50       # ignore LSH buckets bigger than this (generic boilerplate text)
SEED = 1

Path(f"{DATA}/features").mkdir(parents=True, exist_ok=True)
df = pd.read_parquet(f"{DATA}/processed/reviews.parquet", columns=["review_id", "user_id", "prod_id", "review"])
N = len(df)
t0 = time.time()
log = lambda msg: print(f"{msg} ({time.time() - t0:.0f}s)")

# ---- 1. Shingling: words -> integer ids -> one 64-bit number per 3-word shingle ----
TOKEN = re.compile(r"[a-z0-9']+")
vocab = {}
P1, P2 = np.uint64(1_000_003), np.uint64(998_244_353)

shingle_arrays = []
for text in df["review"]:
    ids = np.fromiter((vocab.setdefault(w, len(vocab)) for w in TOKEN.findall(text.lower())), dtype=np.uint64)
    if len(ids) < K:
        shingle_arrays.append(np.empty(0, dtype=np.uint64))
        continue
    s = ids[:-2] * P1 * P2 + ids[1:-1] * P2 + ids[2:]   # unique number for each (w1, w2, w3)
    shingle_arrays.append(np.unique(s))                  # a SET of shingles, sorted
num_shingles = np.array([len(a) for a in shingle_arrays])
keep = np.flatnonzero(num_shingles >= MIN_SHINGLES)
log(f"Shingled {N:,} reviews; {len(keep):,} have >= {MIN_SHINGLES} shingles")

# ---- 2. MinHash signatures (64 hash functions h(x) = (a*x + b) mod p) ----
X = np.concatenate([shingle_arrays[i] for i in keep])
X = ((X >> np.uint64(32)) ^ (X & np.uint64(0xFFFFFFFF)))        # fold to 32 bits
offsets = np.concatenate([[0], np.cumsum(num_shingles[keep])[:-1]])
rng = np.random.default_rng(SEED)
p = np.uint64(4_294_967_311)                                     # prime > 2^32
a = rng.integers(1, 2**31, size=BANDS * ROWS, dtype=np.uint64)
b = rng.integers(0, 2**31, size=BANDS * ROWS, dtype=np.uint64)
sig = np.empty((len(keep), BANDS * ROWS), dtype=np.uint32)
for h in range(BANDS * ROWS):
    sig[:, h] = np.minimum.reduceat((a[h] * X + b[h]) % p, offsets)
del X
log("MinHash signatures done")

# ---- 3. LSH: reviews that agree on all 4 values in any band become candidates ----
cand = []
for band in range(BANDS):
    block = pd.DataFrame(sig[:, band * ROWS:(band + 1) * ROWS])
    block["row"] = np.arange(len(keep))
    key = pd.util.hash_pandas_object(block.iloc[:, :ROWS], index=False).to_numpy()
    order = np.argsort(key, kind="stable")
    k_sorted = key[order]
    starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
    sizes = np.diff(np.r_[starts, len(k_sorted)])
    for st, sz in zip(starts[(sizes >= 2) & (sizes <= MAX_BUCKET)], sizes[(sizes >= 2) & (sizes <= MAX_BUCKET)]):
        members = order[st:st + sz]
        ii, jj = np.triu_indices(sz, k=1)
        cand.append(np.stack([members[ii], members[jj]], axis=1))
cand = np.unique(np.sort(np.concatenate(cand), axis=1), axis=0)
log(f"LSH candidate pairs: {len(cand):,}")

# ---- 4. Exact Jaccard on candidates, then edit distance on the real matches ----
texts = df["review"].to_numpy()
users = df["user_id"].to_numpy()
prods = df["prod_id"].to_numpy()
rows = []
for r1, r2 in cand:
    i, j = keep[r1], keep[r2]
    A, B = shingle_arrays[i], shingle_arrays[j]
    inter = len(np.intersect1d(A, B, assume_unique=True))
    jac = inter / (len(A) + len(B) - inter)
    if jac >= JACCARD_CUTOFF:
        rows.append((i, j, jac, Levenshtein.normalized_similarity(texts[i], texts[j])))
pairs = pd.DataFrame(rows, columns=["a", "b", "jaccard", "edit_similarity"])
log(f"Near-duplicate pairs (Jaccard >= {JACCARD_CUTOFF}): {len(pairs):,}")

pairs["same_user"] = users[pairs.a] == users[pairs.b]
pairs["same_restaurant"] = prods[pairs.a] == prods[pairs.b]
rid = df["review_id"].to_numpy()
pairs["review_id_a"], pairs["review_id_b"] = rid[pairs.a], rid[pairs.b]
# review_id follows date order (set in load_yelpzip.py), so b is the later review.
# The later review in a cross-account pair is the likely copy; the earlier may be the original.
pairs["b_is_later_copy"] = ~pairs["same_user"]
pairs.drop(columns=["a", "b"]).to_parquet(f"{DATA}/features/near_duplicate_pairs.parquet", index=False)

# ---- 5. Per-review features (each pair counts for both of its reviews) ----
both = pd.concat([
    pairs.rename(columns={"review_id_a": "review_id"}).drop(columns="review_id_b")
         .assign(later_copy=False),
    pairs.rename(columns={"review_id_b": "review_id"}).drop(columns="review_id_a")
         .assign(later_copy=lambda d: d["b_is_later_copy"]),
])
both["other_user"] = ~both["same_user"]
agg = both.groupby("review_id").agg(
    num_near_duplicates=("jaccard", "size"),
    max_jaccard=("jaccard", "max"),
    max_edit_similarity=("edit_similarity", "max"),
    dup_by_other_user=("other_user", "max"),         # copied across accounts
    dup_same_restaurant=("same_restaurant", "max"),  # copied within one restaurant
    is_later_copy=("later_copy", "max"),             # posted after a matching review by another account
)
feat = pd.DataFrame({"review_id": rid, "num_shingles": num_shingles}).merge(agg, on="review_id", how="left")
for c in ["num_near_duplicates", "max_jaccard", "max_edit_similarity"]:
    feat[c] = feat[c].fillna(0)
for c in ["dup_by_other_user", "dup_same_restaurant", "is_later_copy"]:
    feat[c] = feat[c].fillna(False).astype(int)
feat["has_near_duplicate"] = (feat["num_near_duplicates"] > 0).astype(int)
feat.to_parquet(f"{DATA}/features/sequences.parquet", index=False)
log(f"Saved {len(feat):,} rows to {DATA}/features/sequences.parquet")

# ---- 6. Success test from the proposal ----
labels = pd.read_parquet(f"{DATA}/processed/reviews.parquet", columns=["review_id", "is_fake"])
check = feat.merge(labels, on="review_id")
print("\nFake share: reviews with vs. without a near-duplicate (proposal success test):")
print(check.groupby("has_near_duplicate").is_fake.agg(reviews="size", fake_share="mean").round(3))
print("\nAmong near-duplicates: copied by another account (1) vs. only the same account (0):")
print(check[check.has_near_duplicate == 1].groupby("dup_by_other_user").is_fake
      .agg(reviews="size", fake_share="mean").round(3))
print("\nAmong cross-account copies: earlier original (0) vs. later copy (1):")
print(check[check.dup_by_other_user == 1].groupby("is_later_copy").is_fake
      .agg(reviews="size", fake_share="mean").round(3))
if len(pairs) == 0:
    print("\nNo near-duplicate pairs found.")
else:
    print(f"\nPairs written by the same user: {pairs.same_user.mean():.1%}   "
          f"same restaurant: {pairs.same_restaurant.mean():.1%}")
