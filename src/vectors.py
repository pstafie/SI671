"""Vectors view (Lecture 4): bag-of-words, SVD, and a kNN classifier with cosine similarity.

Idea: fake reviews may read alike (generic praise, short, over-the-top). We:
  1. turn each review into a BAG-OF-WORDS count vector (L4),
  2. reduce the ~50K-word space to a few dozen dimensions with truncated SVD (L4),
  3. for every review, find its K most similar TRAINING reviews by COSINE
     similarity and use the share of them that are fake as a score (kNN, L4).

This is the only view that uses labels to build a feature, so it is careful:
  - neighbors always come from the TRAIN split only,
  - a review never gets neighbors written by its own reviewer (test reviewers are
    never in train anyway, because load_yelpzip.py splits by reviewer; for train
    reviews we exclude same-reviewer neighbors so their scores behave like test scores).

Usage:
    python src/vectors.py

Output:
    data/features/vectors.parquet   one row per review_id
    printed check of the proposal's success test (held-out F1 vs. baselines)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.preprocessing import OneHotEncoder, normalize

# ---- Settings ----
MAX_WORDS = 50_000     # vocabulary size
N_COMPONENTS = 64      # SVD dimensions
K = 100                # neighbors (tested 20, 50, 100 on a sample: 100 gave the best held-out F1)
N_REFERENCE = 60_000   # training reviews used as the neighbor pool (all 487K is slow on a laptop)
CHUNK = 1_000          # queries per batch (memory: CHUNK x N_REFERENCE floats)
SEED = 0

Path("data/features").mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda msg: print(f"{msg} ({time.time() - t0:.0f}s)")

df = pd.read_parquet("data/processed/reviews.parquet",
                     columns=["review_id", "user_id", "rating", "review", "is_fake", "split"])
train = (df["split"] == "train").to_numpy()

# ---- 1. Bag of words (vocabulary learned on train only) ----
vec = CountVectorizer(max_features=MAX_WORDS, min_df=5, stop_words="english", dtype=np.float32)
vec.fit(df.loc[train, "review"])
Xbow = vec.transform(df["review"])
n_words = np.asarray((Xbow > 0).sum(axis=1)).ravel()
log(f"Bag of words: {Xbow.shape[0]:,} reviews x {Xbow.shape[1]:,} words")

# ---- 2. SVD (fit on train only), then unit length so dot product = cosine ----
svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=SEED)
svd.fit(normalize(Xbow[train]))
Z = normalize(svd.transform(normalize(Xbow))).astype(np.float32)
del Xbow
log(f"SVD to {N_COMPONENTS} dims (explains {svd.explained_variance_ratio_.sum():.1%} of variance)")

# ---- 3. kNN against a pool of training reviews ----
rng = np.random.default_rng(SEED)
ref = rng.choice(np.flatnonzero(train), size=min(N_REFERENCE, train.sum()), replace=False)
Zref = Z[ref].T.copy()                                 # (dims x refs)
y_ref = df["is_fake"].to_numpy()[ref].astype(np.float32)
u_ref = df["user_id"].to_numpy()[ref]
users = df["user_id"].to_numpy()

knn_score = np.empty(len(df), dtype=np.float32)
knn_wscore = np.empty(len(df), dtype=np.float32)
knn_sim = np.empty(len(df), dtype=np.float32)
for start in range(0, len(df), CHUNK):
    stop = min(start + CHUNK, len(df))
    sims = Z[start:stop] @ Zref                          # cosine similarities
    sims[users[start:stop, None] == u_ref[None, :]] = -np.inf   # no same-reviewer neighbors
    top = np.argpartition(-sims, K, axis=1)[:, :K]
    s = np.take_along_axis(sims, top, axis=1)
    y = y_ref[top]
    knn_score[start:stop] = y.mean(axis=1)
    w = np.clip(s, 0, None) + 1e-6
    knn_wscore[start:stop] = (w * y).sum(axis=1) / w.sum(axis=1)
    knn_sim[start:stop] = s.mean(axis=1)
    if (start // CHUNK) % 100 == 0:
        log(f"  kNN {stop:,}/{len(df):,}")
log("kNN done")

feat = pd.DataFrame({
    "review_id": df["review_id"],
    "knn_fake_score": knn_score,            # share of the K nearest training reviews that are fake
    "knn_fake_score_weighted": knn_wscore,  # same, weighted by cosine similarity
    "knn_mean_similarity": knn_sim,         # how typical the text is
    "n_distinct_words": n_words,
})
feat.to_parquet("data/features/vectors.parquet", index=False)
log(f"Saved {len(feat):,} rows to data/features/vectors.parquet")

# ---- 4. Success test: held-out F1 vs. majority-class and rating-only baselines ----
# Thresholds are chosen on TRAIN, then applied unchanged to TEST.
y = df["is_fake"].to_numpy()
test = ~train

def best_threshold(y_true, score):
    p, r, t = precision_recall_curve(y_true, score)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    return t[np.argmax(f[:-1])]

enc = OneHotEncoder().fit(df.loc[train, ["rating"]])
lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(enc.transform(df.loc[train, ["rating"]]), y[train])
rating_score = lr.predict_proba(enc.transform(df[["rating"]]))[:, 1]

results = {
    "Majority class (always 'real')": f1_score(y[test], np.zeros(test.sum())),
    "Rating only (logistic regression)":
        f1_score(y[test], rating_score[test] >= best_threshold(y[train], rating_score[train])),
    f"kNN, cosine, K={K}":
        f1_score(y[test], knn_score[test] >= best_threshold(y[train], knn_score[train])),
    f"kNN, cosine-weighted, K={K}":
        f1_score(y[test], knn_wscore[test] >= best_threshold(y[train], knn_wscore[train])),
}
print("\nProposal success test: held-out F1 on the TEST reviewers")
for name, f in results.items():
    print(f"  {name:<36} F1 = {f:.3f}")

check = feat.assign(is_fake=y)[test]
print("\nTest-set fake share by kNN score:")
print(check.groupby(pd.cut(check.knn_fake_score, [-.01, .05, .15, .3, 1.01],
                           labels=["0-5%", "5-15%", "15-30%", "30%+"]), observed=True)
           .is_fake.agg(reviews="size", fake_share="mean").round(3))
