"""Transfer test: train on YelpZip, score Amazon, and build a blind labeling sheet.

Only PLATFORM-NEUTRAL views are used (as planned in the proposal): itemsets,
sequences, time series, network, and the star rating. The vectors view is left
out because a vocabulary learned from restaurant reviews does not carry over to
video games.

PageRank-type values shrink as a graph grows (they sum to 1 over all nodes), so
they are converted to within-dataset percentiles on both platforms before training.

Steps:
  1. Train gradient-boosted trees on Yelp (fit split), pick the F1-best threshold
     on Yelp validation, and report Yelp test F1 for this platform-neutral model.
  2. Score every Amazon review with the same model and threshold.
  3. Draw 100 flagged + 100 unflagged Amazon reviews at random, shuffle them, and
     write labeling/amazon_labeling.xlsx WITHOUT the model's decision, so labels are blind.
     The answer key goes to labeling/amazon_key.parquet (do not open it before labeling).

Usage (after amazon_prepare.py and the four view scripts with DATA_DIR=data_amazon):
    python src/amazon_transfer.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import GroupShuffleSplit

SEED = 0
N_PER_GROUP = 100
VIEWS = ["itemsets", "sequences", "timeseries", "network"]
SCALE_DEPENDENT = ["network__reviewer_pagerank", "network__reviewer_trust", "network__trust_per_edge",
                   "network__log_trust_per_edge", "network__restaurant_trust",
                   "network__restaurant_log_trust_per_edge"]


def load(root):
    d = pd.read_parquet(f"{root}/processed/reviews.parquet",
                        columns=["review_id", "user_id", "prod_id", "date", "rating", "review", "is_fake", "split"])
    for v in VIEWS:
        f = pd.read_parquet(f"{root}/features/{v}.parquet")
        d = d.merge(f.rename(columns={c: f"{v}__{c}" for c in f.columns if c != "review_id"}),
                    on="review_id", how="left")
    for c in SCALE_DEPENDENT:
        d[c] = d[c].rank(pct=True)
    return d


yelp, amz = load("data"), load("data_amazon")
cols = ["rating"] + [c for c in yelp.columns if "__" in c]
for d in (yelp, amz):
    d[cols] = d[cols].astype("float32").fillna(0)
print(f"Features: {len(cols)}   Yelp reviews: {len(yelp):,}   Amazon reviews: {len(amz):,}")

# ---- 1. Train on Yelp ----
train = yelp[yelp.split == "train"]
test = yelp[yelp.split == "test"]
fi, vi = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(train, groups=train.user_id))
fit, val = train.iloc[fi], train.iloc[vi]
model = HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=63, class_weight="balanced",
                                       random_state=SEED).fit(fit[cols], fit.is_fake)
p, r, t = precision_recall_curve(val.is_fake, model.predict_proba(val[cols])[:, 1])
thr = t[np.argmax((2 * p * r / np.maximum(p + r, 1e-9))[:-1])]
s_test = model.predict_proba(test[cols])[:, 1]
print(f"Platform-neutral model on YELP test: F1 {f1_score(test.is_fake, s_test >= thr):.3f}  "
      f"PR-AUC {average_precision_score(test.is_fake, s_test):.3f}  "
      f"(flags {np.mean(s_test >= thr):.1%} of Yelp test reviews)")

# ---- 2. Score Amazon ----
amz["score"] = model.predict_proba(amz[cols])[:, 1]
amz["flagged_yelp_threshold"] = (amz.score >= thr).astype(int)
yelp_rate = float(np.mean(s_test >= thr))
# The platforms differ (e.g. far more one-review accounts within one Amazon category),
# so the Yelp threshold can flag a very different share of Amazon reviews. We do not
# know Amazon's true fake rate, so we flag the SAME SHARE as on Yelp: the top-scored
# reviews. The labeling sample then tests whether the model's RANKING transfers.
rate_thr = np.quantile(amz.score, 1 - yelp_rate)
amz["flagged"] = (amz.score >= rate_thr).astype(int)
print(f"Amazon: the Yelp threshold would flag {amz.flagged_yelp_threshold.mean():.1%} of reviews")
print(f"Amazon: flagging the same share as on Yelp ({yelp_rate:.1%}) = the top-scored "
      f"{amz.flagged.sum():,} reviews; the labeling sample uses this")
Path("data_amazon").mkdir(exist_ok=True)
amz[["review_id", "score", "flagged", "flagged_yelp_threshold"]].to_parquet("data_amazon/predictions.parquet", index=False)

# ---- 3. Blind labeling sheet ----
rng = np.random.default_rng(SEED)
sample = pd.concat([
    amz[amz.flagged == 1].sample(N_PER_GROUP, random_state=SEED),
    amz[amz.flagged == 0].sample(N_PER_GROUP, random_state=SEED),
]).sample(frac=1, random_state=SEED).reset_index(drop=True)
sample["item"] = np.arange(1, len(sample) + 1)

extra = pd.read_parquet("data_amazon/processed/amazon_extra.parquet")
sample = sample.merge(extra, on="review_id", how="left")

# Reviewer context a human labeler would want (within the sampled products)
amz["day"] = amz.date.dt.normalize()
per_user = amz.groupby("user_id").agg(reviewer_reviews=("review_id", "size"),
                                      reviewer_avg_stars=("rating", "mean"))
same_day = amz.groupby(["user_id", "day"]).size().rename("reviewer_reviews_that_day")
sample["day"] = sample.date.dt.normalize()
sample = (sample.merge(per_user, on="user_id", how="left")
                .merge(same_day, left_on=["user_id", "day"], right_index=True, how="left"))

Path("labeling").mkdir(exist_ok=True)
sample[["item", "review_id", "score", "flagged", "flagged_yelp_threshold"]].to_parquet("labeling/amazon_key.parquet", index=False)

sheet_cols = [
    ("item", "Item", 6), ("prod_key", "Product (ASIN)", 14), ("rating", "Stars", 6),
    ("date", "Date", 11), ("verified_purchase", "Verified purchase", 9), ("helpful_vote", "Helpful votes", 8),
    ("reviewer_reviews", "Reviewer: reviews in sample", 10),
    ("reviewer_reviews_that_day", "Reviewer: reviews that day", 10),
    ("reviewer_avg_stars", "Reviewer: avg stars", 9),
    ("title", "Title", 28), ("text", "Review text", 80),
]
wb = Workbook()
ws = wb.active
ws.title = "Label these"
headers = [h for _, h, _ in sheet_cols] + ["YOUR LABEL", "Notes"]
ws.append(headers)
for row in sample.itertuples(index=False):
    vals = []
    for c, _, _ in sheet_cols:
        v = getattr(row, c)
        if c == "date":
            v = pd.Timestamp(v).date()
        elif c == "verified_purchase":
            v = "yes" if v else "no"
        elif c == "reviewer_avg_stars":
            v = round(float(v), 2)
        vals.append(v)
    ws.append(vals + ["", ""])
for i, (_, _, w) in enumerate(sheet_cols + [(None, None, 12), (None, None, 30)], start=1):
    ws.column_dimensions[ws.cell(1, i).column_letter].width = w
for cell in ws[1]:
    cell.font = Font(bold=True)
    cell.alignment = Alignment(wrap_text=True, vertical="top")
for row in ws.iter_rows(min_row=2):
    for cell in row:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "B2"
label_col = ws.cell(1, len(sheet_cols) + 1).column_letter
dv = DataValidation(type="list", formula1='"fake,real,unsure"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"{label_col}2:{label_col}{len(sample) + 1}")

guide = wb.create_sheet("How to label")
for line in [
    "Label each review as fake, real, or unsure using the dropdown in YOUR LABEL. Use Notes for your reason.",
    "Judge every review on its own. Half of these were flagged by the model and half were not, in random order.",
    "Do NOT open labeling/amazon_key.parquet until you have finished.",
    "",
    "Signs a review may be FAKE (look for several, not just one):",
    "- Generic praise or attack with nothing specific to this game (could be pasted under any product)",
    "- Extreme rating with little reasoning, or text that does not match the star rating",
    "- Mentions the wrong product, or reads like an ad (brand names, 'buy now', links, coupon talk)",
    "- Not a verified purchase AND the reviewer posted several reviews the same day",
    "- Reviewer gives every product 5 stars (or 1 star) and writes very similar short reviews",
    "- Says they received the product free or at a discount in exchange for a review",
    "",
    "Signs a review is REAL:",
    "- Specific details: gameplay, bugs, levels, platform, comparison with other games, how long they played",
    "- Balanced pros and cons, or a rating that fits the text",
    "- Verified purchase, helpful votes from other shoppers, a varied review history",
    "",
    "Use 'unsure' when you honestly cannot tell. Short reviews like 'Great game!' are often unsure.",
    "Reviewer counts only cover the sampled products, not the reviewer's whole Amazon history.",
]:
    guide.append([line])
guide.column_dimensions["A"].width = 110
wb.save("labeling/amazon_labeling.xlsx")
print(f"Wrote labeling/amazon_labeling.xlsx ({len(sample)} reviews, blind) and labeling/amazon_key.parquet")
