"""Streamlit demo: browse what the fake-review detector found.

Run (from the project folder, after the pipeline):
    streamlit run app.py

Pages:
  Overview        headline results: each view vs. all views combined
  Flagged reviews filter the held-out TEST reviews by score and by which view raised a signal;
                  open one to see its text, signals, the restaurant's review timeline, and copies
  Review rings    top Apriori groups by ring score: members, their reviews, and a network picture
  Amazon transfer your hand-labeling results (if labeling/amazon_labeling.xlsx is filled in)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fake Review Mining", layout="wide")

# Signal rules: thresholds where each view's fake share clearly rose in the analysis.
SIGNALS = {
    "Time series": "Posted in a review burst, or 2.5+ stars off the restaurant's earlier average",
    "Sequences": "Near-duplicate of a review by another account",
    "Itemsets": "Reviewer in an Apriori group with ring score > 0.3",
    "Network": "Reviewer in the lowest-trust fifth, or in an isolated 2-5 reviewer community",
    "Vectors": "30%+ of the 100 most similar training reviews are fake",
}


@st.cache_data(show_spinner="Loading reviews and features...")
def load():
    reviews = pd.read_parquet("data/processed/reviews.parquet")
    preds = pd.read_parquet("data/predictions.parquet")[["review_id", "score", "flagged"]]
    ts = pd.read_parquet("data/features/timeseries.parquet")
    sq = pd.read_parquet("data/features/sequences.parquet")
    it = pd.read_parquet("data/features/itemsets.parquet")
    nw = pd.read_parquet("data/features/network.parquet")
    vc = pd.read_parquet("data/features/vectors.parquet")

    low_trust = nw.log_trust_per_edge.quantile(0.2)
    sig = pd.DataFrame({"review_id": ts.review_id})
    sig["Time series"] = ((ts.posted_during_burst == 1) | (ts.rating_deviation.abs() >= 2.5)).to_numpy()
    sig = sig.merge(sq[["review_id", "dup_by_other_user"]], on="review_id")
    sig["Sequences"] = sig.pop("dup_by_other_user") == 1
    sig = sig.merge(it[["review_id", "max_ring_score"]], on="review_id")
    sig["Itemsets"] = sig.pop("max_ring_score") > 0.3
    sig = sig.merge(nw[["review_id", "log_trust_per_edge", "community_size"]], on="review_id")
    sig["Network"] = (sig.pop("log_trust_per_edge") <= low_trust) | sig.pop("community_size").between(2, 5)
    sig = sig.merge(vc[["review_id", "knn_fake_score"]], on="review_id")
    sig["Vectors"] = sig.pop("knn_fake_score") >= 0.3

    names = {}
    mapping = Path("data/raw/productIdMapping")
    if mapping.exists():
        m = pd.read_csv(mapping, sep="\t", header=None, names=["name", "prod_id"], quoting=3)
        names = dict(zip(m.prod_id, m.name))
    reviews["restaurant"] = reviews.prod_id.map(names).fillna("Restaurant " + reviews.prod_id.astype(str))
    reviews["label"] = reviews.is_fake.map({1: "fake (Yelp-filtered)", 0: "real"})
    reviews["user_reviews"] = reviews.user_id.map(reviews.groupby("user_id").size())

    test = (reviews[reviews.split == "test"].merge(preds, on="review_id")
            .merge(sig, on="review_id")
            .merge(ts[["review_id", "rating_deviation", "same_day_reviews", "burst_ratio"]], on="review_id")
            .merge(sq[["review_id", "max_jaccard", "is_later_copy"]], on="review_id")
            .merge(nw[["review_id", "reviewer_degree", "community_size"]], on="review_id")
            .merge(vc[["review_id", "knn_fake_score"]], on="review_id"))
    test["n_signals"] = test[list(SIGNALS)].sum(axis=1)
    groups = pd.read_parquet("data/features/reviewer_groups.parquet")
    pairs = pd.read_parquet("data/features/near_duplicate_pairs.parquet")
    return reviews, test, groups, pairs


reviews, test, groups, pairs = load()

st.sidebar.title("Fake Review Mining")
st.sidebar.caption("SI 671 project: five data-mining views on YelpZip")
page = st.sidebar.radio("Page", ["Overview", "Flagged reviews", "Review rings", "Amazon transfer"])

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Detecting fake reviews with five data-mining views")
    res = pd.read_csv("results/view_comparison.csv")
    best = res[(res.setup == "All views") & (res.model == "trees")].iloc[0]
    rating = res[res.setup == "Star rating only"].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test F1, all views", f"{best.f1:.3f}", f"{best.f1 - rating.f1:+.3f} vs. rating only")
    c2.metric("Precision", f"{best.precision:.1%}")
    c3.metric("Recall", f"{best.recall:.1%}")
    c4.metric("Test reviews", f"{len(test):,}", f"{test.is_fake.mean():.1%} fake", delta_color="off", delta_arrow="off")

    left, right = st.columns([3, 2])
    with left:
        if Path("figures/f1_by_view.png").exists():
            st.image("figures/f1_by_view.png")
    with right:
        st.subheader("What each view looks for")
        st.table(pd.DataFrame({"Signal raised when": SIGNALS}))
    st.subheader("All comparisons")
    st.dataframe(res.round(3), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Flagged reviews
elif page == "Flagged reviews":
    st.title("Flagged reviews (held-out test set)")
    c1, c2, c3 = st.columns([2, 3, 2])
    min_score = c1.slider("Minimum detector score", 0.0, 1.0, 0.8, 0.05)
    need = c2.multiselect("Must have signals from", list(SIGNALS))
    truth = c3.selectbox("Yelp label", ["All", "Fake only", "Real only"])
    view = test[test.score >= min_score]
    for s in need:
        view = view[view[s]]
    if truth != "All":
        view = view[view.is_fake == (1 if truth == "Fake only" else 0)]
    view = view.sort_values("score", ascending=False)

    st.caption(f"{len(view):,} reviews match; {view.is_fake.mean():.1%} of them are Yelp-filtered fakes "
               f"(base rate {test.is_fake.mean():.1%})." if len(view) else "No reviews match.")
    show = view[["review_id", "score", "label", "restaurant", "rating", "date", "n_signals"] + list(SIGNALS)].head(500)
    st.dataframe(show.assign(date=show.date.dt.date).round({"score": 3}), hide_index=True, width="stretch")

    if len(view):
        rid = st.selectbox("Open a review", view.review_id.head(500),
                           format_func=lambda r: f"#{r}  score {view.set_index('review_id').score[r]:.2f}  "
                                                 f"{view.set_index('review_id').restaurant[r]}")
        r = view.set_index("review_id").loc[rid]
        a, b = st.columns([3, 2])
        with a:
            st.subheader(f"{r.restaurant}  ·  {'★' * int(r.rating)}  ·  {r.date.date()}")
            st.write(r.review)
            st.caption(f"Yelp label: **{r.label}** · detector score {r.score:.2f} · "
                       f"reviewer wrote {int(r.user_reviews)} review(s)")
        with b:
            st.subheader("Signals")
            for s, why in SIGNALS.items():
                st.write(("🔴 " if r[s] else "⚪ ") + f"**{s}**: {why}")
            st.caption(f"Rating vs. earlier average: {r.rating_deviation:+.1f} · same-day reviews: "
                       f"{int(r.same_day_reviews)} · kNN fake share: {r.knn_fake_score:.0%} · "
                       f"max text Jaccard: {r.max_jaccard:.2f}")

        st.subheader("This restaurant's daily reviews (±60 days)")
        rest = reviews[reviews.prod_id == r.prod_id]
        win = rest[(rest.date - r.date).abs() <= pd.Timedelta(days=60)]
        daily = (win.assign(day=win.date.dt.normalize())
                    .groupby(["day", "label"]).size().unstack(fill_value=0)
                    .reindex(pd.date_range(r.date - pd.Timedelta(days=60), r.date + pd.Timedelta(days=60)),
                             fill_value=0))
        st.bar_chart(daily, color=["#c0392b", "#9a9a9a"][:daily.shape[1]] if daily.shape[1] == 2 else None)

        dup = pairs[(pairs.review_id_a == rid) | (pairs.review_id_b == rid)]
        if len(dup):
            st.subheader("Near-duplicate texts")
            other = np.where(dup.review_id_a == rid, dup.review_id_b, dup.review_id_a)
            d = reviews.set_index("review_id").loc[other, ["user_id", "restaurant", "date", "label", "review"]]
            d.insert(0, "jaccard", dup.jaccard.round(2).to_numpy())
            st.dataframe(d.reset_index(), hide_index=True, width="stretch")

# ------------------------------------------------------------------ Review rings
elif page == "Review rings":
    st.title("Review rings found by Apriori")
    st.caption("Groups of reviewers who repeatedly review the same restaurants in the same month. "
               "Ring score = Jaccard x concentration (how much of their activity is the group).")
    min_ring = st.slider("Minimum ring score", 0.0, 1.0, 0.3, 0.05)
    g = groups[groups.ring_score >= min_ring].copy()
    user_fake = reviews.groupby("user_id").is_fake.mean()
    g["member_fake_share"] = g.members.apply(lambda m: float(np.mean([user_fake[u] for u in m])))
    st.caption(f"{len(g):,} groups · members' average Yelp-filtered share: {g.member_fake_share.mean():.1%} "
               f"(all reviewers: {user_fake.mean():.1%})")
    st.dataframe(g[["group_id", "members", "size", "support", "n_restaurants", "jaccard", "concentration",
                    "ring_score", "member_fake_share"]].head(300).round(2),
                 hide_index=True, width="stretch")

    if len(g):
        gid = st.selectbox("Open a group", g.group_id.head(300))
        members = list(g.set_index("group_id").members[gid])
        rv = reviews[reviews.user_id.isin(members)].sort_values("date")
        st.subheader(f"Group {gid}: reviewers {', '.join(map(str, members))}")
        st.dataframe(rv[["user_id", "restaurant", "date", "rating", "label", "review"]]
                     .assign(date=rv.date.dt.date), hide_index=True, width="stretch")

        G = nx.Graph()
        for row in rv.itertuples():
            G.add_edge(f"R{row.user_id}", row.restaurant)
        pos = nx.spring_layout(G, seed=0)
        users = [n for n in G if n.startswith("R") and n[1:].isdigit() and int(n[1:]) in members]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#bbbbbb")
        nx.draw_networkx_nodes(G, pos, nodelist=users, node_color="#222222", node_size=260, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=[n for n in G if n not in users], node_color="#9a9a9a",
                               node_shape="s", node_size=160, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=7, ax=ax)
        ax.set_title("Reviewers (dark circles) and the restaurants they reviewed (grey squares)", fontsize=9)
        ax.axis("off")
        st.pyplot(fig)

# ------------------------------------------------------------------ Amazon transfer
else:
    st.title("Amazon transfer test")
    lab, key = Path("labeling/amazon_labeling.xlsx"), Path("labeling/amazon_key.parquet")
    if not (lab.exists() and key.exists()):
        st.info("Run src/amazon_transfer.py and fill in labeling/amazon_labeling.xlsx to see results here.")
    else:
        labels = pd.read_excel(lab, sheet_name="Label these")
        labels = labels.rename(columns={"Item": "item", "YOUR LABEL": "label"})
        d = pd.read_parquet(key).merge(labels, on="item")
        d["label"] = d.label.astype(str).str.lower().str.strip()
        d = d[d.label.isin(["fake", "real", "unsure"])]
        d["model"] = d.flagged.map({1: "flagged (top 23%)", 0: "not flagged"})
        st.caption("A detector trained on Yelp scored Amazon Video Games reviews; 100 flagged and 100 "
                   "unflagged reviews were hand-labeled blind.")
        tab = pd.crosstab(d.model, d.label)
        st.dataframe(tab, width="stretch")
        share = pd.crosstab(d.model, d.label, normalize="index")
        st.bar_chart(share, horizontal=True, stack=True)
        st.dataframe(d[["item", "model", "label", "Stars", "Verified purchase", "Title", "Review text", "Notes"]],
                     hide_index=True, width="stretch")
