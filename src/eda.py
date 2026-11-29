"""First look at the data: how do fake and real reviews differ?

Usage:
    python src/eda.py

Writes figures to figures/ and prints a summary table. These numbers go in
the report's Data section and hint at which views will help most.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

df = pd.read_parquet("data/processed/reviews.parquet")
df["label"] = df["is_fake"].map({0: "real", 1: "fake"})
df["length_words"] = df["review"].str.split().str.len()

# Reviewer activity: fake reviews often come from one-off accounts
per_user = df.groupby("user_id").size().rename("user_review_count")
df = df.join(per_user, on="user_id")

summary = df.groupby("label").agg(
    reviews=("review_id", "size"),
    mean_rating=("rating", "mean"),
    share_5_star=("rating", lambda r: (r == 5).mean()),
    median_words=("length_words", "median"),
    median_user_reviews=("user_review_count", "median"),
)
print(summary.round(2))
summary.round(3).to_csv(FIG / "summary_by_label.csv")

# 1. Rating distribution by label
ax = (df.groupby("label").rating.value_counts(normalize=True)
        .unstack(0).sort_index().plot.bar(figsize=(6, 4), color=["#888888", "#222222"]))
ax.set(xlabel="Star rating", ylabel="Share of reviews", title="Ratings: fake vs. real")
plt.tight_layout(); plt.savefig(FIG / "ratings_by_label.png", dpi=150); plt.close()

# 2. Reviews per month, with fake share (time-series view preview)
monthly = df.set_index("date").groupby(pd.Grouper(freq="MS")).is_fake.agg(["size", "mean"])
fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(monthly.index, monthly["size"], color="#222222")
ax1.set(ylabel="Reviews per month", title="Review volume and fake share over time")
ax2 = ax1.twinx()
ax2.plot(monthly.index, monthly["mean"], color="#888888", linestyle="--")
ax2.set_ylabel("Fake share (dashed)")
plt.tight_layout(); plt.savefig(FIG / "monthly_volume.png", dpi=150); plt.close()

# 3. Reviewer activity by label (network/itemset view preview)
ax = df.boxplot(column="user_review_count", by="label", figsize=(5, 4), showfliers=False)
ax.set(yscale="log", ylabel="Reviews written by the reviewer", title="")
plt.suptitle(""); plt.tight_layout(); plt.savefig(FIG / "reviewer_activity.png", dpi=150); plt.close()

print(f"Figures saved to {FIG}/")
