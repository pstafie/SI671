"""Itemsets view (Lecture 3): reviewer groups found with Apriori.

Idea: review rings are groups of accounts that keep reviewing the same
restaurants at the same time. In itemset terms:
  - TRANSACTION = one restaurant in one calendar month
  - ITEMS       = the reviewers who reviewed it that month
  - a FREQUENT ITEMSET = a set of reviewers who appear together in several
    transactions, i.e. who repeatedly review the same places around the same time.

We run Apriori level by level (L3): frequent single reviewers -> frequent pairs
-> frequent triples, using the Apriori property that every subset of a frequent
itemset must itself be frequent. Groups are then ranked by support, lift, and
Jaccard similarity (all from L3).

Why restaurant-months instead of whole restaurants? Popular restaurants have
thousands of regulars, so "reviewed the same restaurant at some point" pairs up
~144M mostly innocent pairs. Requiring the same month keeps the coordinated
pattern and drops the noise (about 2.5M pair counts in total).

Usage:
    python src/itemsets.py

Output:
    data/features/itemsets.parquet         one row per review_id
    data/features/reviewer_groups.parquet  every frequent pair/triple with support, lift, Jaccard
    printed check of the proposal's success test

Labels are NOT used to build any feature, only to report the check at the end.
"""
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import os

# Where to read/write. Default = YelpZip. The Amazon pipeline sets DATA_DIR=data_amazon.
DATA = os.environ.get("DATA_DIR", "data")
FIG = os.environ.get("FIG_DIR", "figures")

# ---- Settings ----
MIN_SUPPORT = 2        # a group must co-occur in at least this many restaurant-months...
MIN_RESTAURANTS = 2    # ...spread over at least this many different restaurants
MAX_TRANSACTION = 60   # skip restaurant-months with more reviewers than this (busy months = noise)
SEED = 0

Path(f"{DATA}/features").mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda msg: print(f"{msg} ({time.time() - t0:.0f}s)")

df = pd.read_parquet(f"{DATA}/processed/reviews.parquet",
                     columns=["review_id", "user_id", "prod_id", "date"])
df["month"] = df["date"].dt.to_period("M").astype(str)
df["txn"] = df["prod_id"].astype(str) + "|" + df["month"]

# Only reviewers with >= 2 reviews can be part of a repeated group
n_reviews = df.groupby("user_id").size()
active = df[df.user_id.map(n_reviews) >= 2]

txns = active.groupby("txn")["user_id"].apply(lambda s: sorted(set(s)))
txns = txns[txns.str.len().between(2, MAX_TRANSACTION)]
txn_prod = {t: t.split("|")[0] for t in txns.index}
T = len(txns)
log(f"Transactions (restaurant-months with 2..{MAX_TRANSACTION} active reviewers): {T:,}")

# ---- Apriori level 1: frequent single reviewers ----
sup1 = Counter(u for users in txns for u in users)
freq1 = {u for u, c in sup1.items() if c >= MIN_SUPPORT}
log(f"Level 1: {len(freq1):,} reviewers appear in >= {MIN_SUPPORT} transactions")

# ---- Apriori level 2: pairs, counted only among frequent singles ----
pair_txns = defaultdict(list)
for t, users in txns.items():
    users = [u for u in users if u in freq1]
    for pair in combinations(users, 2):
        pair_txns[pair].append(t)

def keep(tlist):
    return len(tlist) >= MIN_SUPPORT and len({txn_prod[t] for t in tlist}) >= MIN_RESTAURANTS

freq2 = {p: ts for p, ts in pair_txns.items() if keep(ts)}
del pair_txns
log(f"Level 2: {len(freq2):,} frequent reviewer pairs")

# ---- Apriori level 3: candidate triples whose 3 sub-pairs are all frequent ----
partners = defaultdict(set)
for a, b in freq2:
    partners[a].add(b); partners[b].add(a)
freq3 = {}
for a, b in freq2:
    for c in partners[a] & partners[b]:
        if c > b:  # a < b < c, each triple generated once
            ts = sorted(set(freq2[(a, b)]) & set(freq2[(a, c)]) & set(freq2[(b, c)]))
            if keep(ts):
                freq3[(a, b, c)] = ts
log(f"Level 3: {len(freq3):,} frequent reviewer triples")

# ---- Rank groups: support, lift, Jaccard, concentration ----
# Lift gets astronomically large here (most reviewers are rare), so we keep log10(lift)
# and rank by Jaccard and concentration instead, which separated rings from friends
# when we checked them against the labels.
restaurants = active.groupby("user_id")["prod_id"].apply(set)
rows = []
for itemset, ts in list(freq2.items()) + list(freq3.items()):
    sup = len(ts)
    expected = T * np.prod([sup1[u] / T for u in itemset])        # if reviewers acted independently
    sets = [restaurants[u] for u in itemset]
    rows.append({
        "members": list(itemset), "size": len(itemset), "support": sup,
        "n_restaurants": len({txn_prod[t] for t in ts}),
        "log_lift": np.log10(sup / expected),
        "jaccard": len(set.intersection(*sets)) / len(set.union(*sets)),
        # Share of the MOST active member's reviews that happen inside the group.
        # Near 1 = accounts that exist mainly to review together (a ring);
        # near 0 = busy reviewers who sometimes overlap (friends, Yelp events).
        "concentration": sup / max(n_reviews[u] for u in itemset),
    })
groups = pd.DataFrame(rows, columns=["members", "size", "support", "n_restaurants",
                                    "log_lift", "jaccard", "concentration"])
groups["ring_score"] = groups["jaccard"] * groups["concentration"]
groups = groups.sort_values(["ring_score", "support"], ascending=False).reset_index(drop=True)
groups["group_id"] = groups.index
groups.to_parquet(f"{DATA}/features/reviewer_groups.parquet", index=False)
log(f"Saved {len(groups):,} groups to {DATA}/features/reviewer_groups.parquet")

# ---- Per-reviewer, then per-review features ----
member = groups.explode("members").rename(columns={"members": "user_id"})
per_user = member.groupby("user_id").agg(
    num_groups=("group_id", "size"),
    max_group_size=("size", "max"),
    max_group_support=("support", "max"),
    max_group_log_lift=("log_lift", "max"),
    max_jaccard=("jaccard", "max"),
    max_concentration=("concentration", "max"),
    max_ring_score=("ring_score", "max"),
)
per_user["num_partners"] = pd.Series({u: len(p) for u, p in partners.items()})

# Was this specific review posted in a restaurant-month shared with a group partner?
group_txns = set()
for ts in list(freq2.values()) + list(freq3.values()):
    group_txns.update(ts)
pair_members = defaultdict(set)
for (a, b), ts in freq2.items():
    for t in ts:
        pair_members[t].update((a, b))

feat = df[["review_id", "user_id", "txn"]].merge(per_user, on="user_id", how="left")
feat["review_with_partner"] = [
    int(t in group_txns and u in pair_members[t]) for u, t in zip(feat.user_id, feat.txn)
]
fill = ["num_groups", "max_group_size", "max_group_support", "max_group_log_lift",
        "max_jaccard", "max_concentration", "max_ring_score", "num_partners"]
feat[fill] = feat[fill].fillna(0)
feat["in_suspicious_group"] = (feat["num_groups"] > 0).astype(int)
feat = feat.drop(columns=["user_id", "txn"]).sort_values("review_id")
feat.to_parquet(f"{DATA}/features/itemsets.parquet", index=False)
log(f"Saved {len(feat):,} rows to {DATA}/features/itemsets.parquet")

# ---- Success test from the proposal: groups vs. random groups of the same size ----
labels = pd.read_parquet(f"{DATA}/processed/reviews.parquet", columns=["review_id", "user_id", "is_fake"])
user_fake = labels.groupby("user_id").is_fake.mean()
group_rate = member.user_id.map(user_fake).mean()

if len(groups) == 0:
    print("\nNo frequent reviewer groups found; itemset features are all zero. Skipping checks.")
    raise SystemExit
# Random baseline matched on activity: group members review more than average, and
# active reviewers are rarely fake, so an unmatched random sample would be unfair.
bins = [1, 2, 3, 5, 10, 30, np.inf]
pool = pd.DataFrame({"n": n_reviews[n_reviews >= 2]})
pool["fake"] = user_fake[pool.index]
pool["bin"] = pd.cut(pool.n, bins)
member["bin"] = pd.cut(member.user_id.map(n_reviews), bins)
rng = np.random.default_rng(SEED)
random_rates = []
for _ in range(20):
    draws = [pool[pool.bin == b].fake.sample(k, replace=True, random_state=rng.integers(1e9)).to_numpy()
             for b, k in member.bin.value_counts().items() if k > 0]
    random_rates.append(np.concatenate(draws).mean())
print("\nProposal success test (reviewer fake share):")
print(f"  members of Apriori groups:                         {group_rate:.3f}")
print(f"  random reviewers, same count and activity (x20):  {np.mean(random_rates):.3f} +/- {np.std(random_rates):.3f}")

gm = member.assign(fake=member.user_id.map(user_fake))
print("\nReviewer fake share by group concentration (rings vs. friends):")
print(gm.groupby(pd.cut(gm.concentration, [0, .1, .25, .5, 1.01])).fake.agg(members="size", fake_share="mean").round(3))
print("\nReviewer fake share by group Jaccard:")
print(gm.groupby(pd.cut(gm.jaccard, [0, .1, .25, .5, 1.01])).fake.agg(members="size", fake_share="mean").round(3))
print("\nTop 5 groups by ring score (Jaccard x concentration):")
print(groups.head(5)[["members", "size", "support", "n_restaurants", "jaccard", "concentration"]]
      .round(2).to_string(index=False))
