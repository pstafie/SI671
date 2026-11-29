"""Network view (Lecture 7): trust propagation and review-ring communities.

Two graphs:
  A. BIPARTITE reviewer-restaurant graph (edge = a review). On it we compute
     - degree centrality (how many restaurants a reviewer reviewed, how many
       reviewers a restaurant has),
     - plain PageRank,
     - Topic-Specific (Personalized) PageRank seeded on trusted reviewers. This
       is the TrustRank idea from the L7 "link spam" slide: trust flows out from
       a trusted seed set, and accounts that mostly connect to each other
       receive little of it.
  B. REVIEWER co-review graph (edge = two reviewers reviewed the same restaurant
     in the same month, weight = how many times). COMMUNITY DETECTION (Louvain,
     L7) finds tight groups that may be review rings.

Trusted seeds are chosen WITHOUT labels: long-standing reviewers with at least
SEED_MIN_REVIEWS reviews spread over at least SEED_MIN_DAYS days. (Real TrustRank
uses hand-checked seeds; we use this label-free proxy so nothing leaks.)

Usage:
    python src/network.py

Output:
    data/features/network.parquet       one row per review_id
    data/features/communities.parquet   one row per reviewer in the co-review graph
    printed checks of the proposal's success tests
"""
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import os

# Where to read/write. Default = YelpZip. The Amazon pipeline sets DATA_DIR=data_amazon.
DATA = os.environ.get("DATA_DIR", "data")
FIG = os.environ.get("FIG_DIR", "figures")

# ---- Settings ----
SEED_MIN_REVIEWS = 20     # trusted seed: at least this many reviews...
SEED_MIN_DAYS = 365       # ...spread over at least this many days
ALPHA = 0.85              # PageRank damping (L7 default)
MAX_TRANSACTION = 60      # co-review graph: skip restaurant-months with more active reviewers
                          # (same as itemsets.py; a cap of 20 dropped most ring members)
RANDOM_STATE = 0

Path(f"{DATA}/features").mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = lambda msg: print(f"{msg} ({time.time() - t0:.0f}s)")

df = pd.read_parquet(f"{DATA}/processed/reviews.parquet",
                     columns=["review_id", "user_id", "prod_id", "date"])
U = lambda u: f"u{u}"
P = lambda p: f"p{p}"

# ================= A. Bipartite reviewer-restaurant graph =================
edges = df[["user_id", "prod_id"]].drop_duplicates()
G = nx.Graph()
G.add_edges_from(zip(edges.user_id.map(U), edges.prod_id.map(P)))
log(f"Bipartite graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

# Trusted seeds (label-free)
span = df.groupby("user_id").agg(n=("review_id", "size"), first=("date", "min"), last=("date", "max"))
span["days"] = (span["last"] - span["first"]).dt.days
seeds = span[(span.n >= SEED_MIN_REVIEWS) & (span.days >= SEED_MIN_DAYS)].index
if len(seeds) < 500:
    # Fallback for datasets where few reviewers pass the rule (e.g. one Amazon category):
    # take the 1% most established reviewers by review count, then time span.
    seeds = span.sort_values(["n", "days"], ascending=False).index[:max(500, len(span) // 100)]
    log(f"Few reviewers met the seed rule; using the {len(seeds):,} most established instead")
log(f"Trusted seeds: {len(seeds):,} reviewers")

pr = nx.pagerank(G, alpha=ALPHA)
log("PageRank done")
trust = nx.pagerank(G, alpha=ALPHA, personalization={U(u): 1.0 for u in seeds})
log("Personalized PageRank (TrustRank) done")

deg = dict(G.degree())
reviewers = pd.DataFrame({"user_id": span.index})
reviewers["reviewer_degree"] = reviewers.user_id.map(lambda u: deg[U(u)])
reviewers["reviewer_pagerank"] = reviewers.user_id.map(lambda u: pr[U(u)])
reviewers["reviewer_trust"] = reviewers.user_id.map(lambda u: trust[U(u)])
# Trust per connection: PageRank grows with degree, so normalize it out.
reviewers["trust_per_edge"] = reviewers.reviewer_trust / reviewers.reviewer_degree
reviewers["log_trust_per_edge"] = np.log10(reviewers.trust_per_edge)
reviewers["is_seed"] = reviewers.user_id.isin(seeds).astype(int)

restaurants = pd.DataFrame({"prod_id": df.prod_id.unique()})
restaurants["restaurant_degree"] = restaurants.prod_id.map(lambda p: deg[P(p)])
restaurants["restaurant_trust"] = restaurants.prod_id.map(lambda p: trust[P(p)])
restaurants["restaurant_log_trust_per_edge"] = np.log10(
    restaurants.restaurant_trust / restaurants.restaurant_degree)

# Do they review obscure places? (mean degree of the restaurants they reviewed)
pd_deg = edges.merge(restaurants[["prod_id", "restaurant_degree"]], on="prod_id")
reviewers = reviewers.merge(
    pd_deg.groupby("user_id").restaurant_degree.mean().rename("mean_restaurant_degree"),
    on="user_id")
del G

# ================= B. Reviewer co-review graph + communities =================
n_reviews = span["n"]
active = df[df.user_id.map(n_reviews) >= 2].copy()
active["txn"] = active.prod_id.astype(str) + "|" + active.date.dt.to_period("M").astype(str)
txns = active.groupby("txn").user_id.apply(lambda s: sorted(set(s)))
txns = txns[txns.str.len().between(2, MAX_TRANSACTION)]
weights = Counter(pair for users in txns for pair in combinations(users, 2))
H = nx.Graph()
H.add_weighted_edges_from((a, b, w) for (a, b), w in weights.items())
del weights
log(f"Co-review graph: {H.number_of_nodes():,} reviewers, {H.number_of_edges():,} edges")

comms = nx.community.louvain_communities(H, weight="weight", seed=RANDOM_STATE)
log(f"Louvain: {len(comms):,} communities")

rows = []
for cid, members in enumerate(comms):
    sub = H.subgraph(members)
    size = len(members)
    internal_w = sub.size(weight="weight")
    total_w = sum(d for _, d in H.degree(members, weight="weight"))
    rows.append({
        "community_id": cid, "community_size": size,
        "community_density": nx.density(sub) if size > 1 else 0.0,
        # Share of the members' co-review weight that stays inside the community:
        # near 1 = an isolated clique (ring-like); low = part of the wider scene.
        "community_insularity": 2 * internal_w / total_w if total_w else 0.0,
        "community_mean_reviews": float(np.mean([n_reviews[u] for u in members])),
    })
cstats = pd.DataFrame(rows)
membership = pd.DataFrame([(u, cid) for cid, m in enumerate(comms) for u in m],
                          columns=["user_id", "community_id"]).merge(cstats, on="community_id")
membership["co_review_degree"] = membership.user_id.map(dict(H.degree()))
membership.to_parquet(f"{DATA}/features/communities.parquet", index=False)

# ================= Per-review features =================
feat = (df[["review_id", "user_id", "prod_id"]]
        .merge(reviewers, on="user_id", how="left")
        .merge(restaurants, on="prod_id", how="left")
        .merge(membership.drop(columns="community_id"), on="user_id", how="left"))
for c in ["community_size", "community_density", "community_insularity",
          "community_mean_reviews", "co_review_degree"]:
    feat[c] = feat[c].fillna(0)
feat["in_community"] = (feat.community_size > 0).astype(int)
feat = feat.drop(columns=["user_id", "prod_id"]).sort_values("review_id")
feat.to_parquet(f"{DATA}/features/network.parquet", index=False)
log(f"Saved {len(feat):,} rows to {DATA}/features/network.parquet")

# ================= Proposal success tests =================
labels = pd.read_parquet(f"{DATA}/processed/reviews.parquet", columns=["review_id", "user_id", "is_fake"])
check = feat.merge(labels, on="review_id")

print("\nTest 1: low-trust reviewers are more often fake (reviews by quintile of trust per edge):")
q = pd.qcut(check.log_trust_per_edge.rank(method="first"), 5, labels=["1 lowest", "2", "3", "4", "5 highest"])
print(check.groupby(q, observed=True).is_fake.agg(reviews="size", fake_share="mean").round(3))

print("\nCommunities: fake share of reviews by Louvain community size")
print("(small isolated communities = cliques cut off from the wider reviewer scene):")
ic = check[check.in_community == 1]
print(ic.groupby(pd.cut(ic.community_size, [0, 2, 5, 20, 1000, 1e7],
                        labels=["2", "3-5", "6-20", "21-1000", "1000+"]), observed=True)
        .is_fake.agg(reviews="size", fake_share="mean").round(3))

# Test 2: do the Apriori rings fall inside single Louvain communities?
groups_path = Path(f"{DATA}/features/reviewer_groups.parquet")
if groups_path.exists():
    groups = pd.read_parquet(groups_path)
    cmap = dict(zip(membership.user_id, membership.community_id))
    groups["same_community"] = groups.members.apply(
        lambda m: len({cmap.get(u, -1) for u in m}) == 1 and cmap.get(m[0], -1) != -1)
    rings = groups[groups.ring_score > 0.3]
    print(f"\nTest 2: Apriori groups whose members all sit in ONE Louvain community")
    print(f"  high ring-score groups (> 0.3): {rings.same_community.mean():.1%} of {len(rings):,}")
    print(f"  all groups:                     {groups.same_community.mean():.1%} of {len(groups):,}")
else:
    print("\n(Run src/itemsets.py first to check overlap with Apriori groups.)")
