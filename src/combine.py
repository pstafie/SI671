"""Combined detector: join the five views and compare them.

Steps:
  1. Join the five feature files on review_id (plus the star rating as a baseline).
  2. Split TRAIN reviewers again into fit (80%) and validation (20%), by reviewer.
     Models are fit on "fit"; the classification threshold that maximizes F1 is
     chosen on "validation"; everything is reported on TEST, which was never touched.
  3. Compare: each view alone, all views together, and all views minus one
     (shows what each view adds that the others don't).
  4. Measure which views the final model relies on (permutation importance by view).

Models:
  - Logistic regression (simple, interpretable baseline for the combined set)
  - Gradient-boosted trees (scikit-learn HistGradientBoostingClassifier): handles
    features on very different scales and non-linear patterns (e.g. trust levels).

Usage:
    python src/combine.py      (run the five view scripts first)

Output:
    results/view_comparison.csv       precision, recall, F1, PR-AUC per setup
    results/view_importance.csv       drop in PR-AUC when each view is shuffled
    figures/f1_by_view.png            the main results chart for the report
    data/predictions.parquet          test-set scores, for the demo app
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
t0 = time.time()
log = lambda msg: print(f"{msg} ({time.time() - t0:.0f}s)")

# ---- 1. Join features (prefix each view's columns so names never clash) ----
VIEW_FILES = {
    "itemsets": "data/features/itemsets.parquet",
    "vectors": "data/features/vectors.parquet",
    "sequences": "data/features/sequences.parquet",
    "timeseries": "data/features/timeseries.parquet",
    "network": "data/features/network.parquet",
}
VIEW_LABELS = {"itemsets": "Itemsets (L3)", "vectors": "Vectors (L4)", "sequences": "Sequences (L5)",
               "timeseries": "Time series (L6)", "network": "Network (L7)", "rating": "Star rating only"}

data = pd.read_parquet("data/processed/reviews.parquet",
                       columns=["review_id", "user_id", "prod_id", "rating", "is_fake", "split"])
views = {"rating": ["rating"]}
for view, path in VIEW_FILES.items():
    f = pd.read_parquet(path)
    f = f.rename(columns={c: f"{view}__{c}" for c in f.columns if c != "review_id"})
    views[view] = [c for c in f.columns if c != "review_id"]
    data = data.merge(f, on="review_id", how="left")
all_cols = [c for cols in views.values() for c in cols]
data[all_cols] = data[all_cols].astype("float32").fillna(0)
log(f"Joined {len(data):,} reviews x {len(all_cols)} features from {len(VIEW_FILES)} views + rating")

# ---- 2. fit / validation / test ----
train_all = data[data.split == "train"]
test = data[data.split == "test"]
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
fit_idx, val_idx = next(gss.split(train_all, groups=train_all.user_id))
fit, val = train_all.iloc[fit_idx], train_all.iloc[val_idx]
print(f"Fit: {len(fit):,}   validation: {len(val):,}   test: {len(test):,} reviews "
      f"(fake share {fit.is_fake.mean():.3f} / {val.is_fake.mean():.3f} / {test.is_fake.mean():.3f})")

def make_model(kind):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                          class_weight="balanced", random_state=SEED)

def evaluate(name, cols, kind="trees"):
    model = make_model(kind).fit(fit[cols], fit.is_fake)
    s_val = model.predict_proba(val[cols])[:, 1]
    p, r, t = precision_recall_curve(val.is_fake, s_val)
    thr = t[np.argmax((2 * p * r / np.maximum(p + r, 1e-9))[:-1])]
    s_test = model.predict_proba(test[cols])[:, 1]
    pred = s_test >= thr
    row = {"setup": name, "model": kind, "n_features": len(cols),
           "precision": precision_score(test.is_fake, pred), "recall": recall_score(test.is_fake, pred),
           "f1": f1_score(test.is_fake, pred), "pr_auc": average_precision_score(test.is_fake, s_test)}
    log(f"  {name:<34} {kind:<6} F1 {row['f1']:.3f}  P {row['precision']:.3f}  R {row['recall']:.3f}  PR-AUC {row['pr_auc']:.3f}")
    return row, model, s_test, thr

# ---- 3. Comparisons ----
rows = []
print("\nEach view alone:")
for v in views:
    rows.append(evaluate(VIEW_LABELS[v], views[v])[0])

print("\nAll views combined:")
rows.append(evaluate("All views (logistic regression)", all_cols, "logreg")[0])
row, final_model, final_scores, final_thr = evaluate("All views", all_cols)
rows.append(row)

print("\nAll views minus one (what each view adds):")
for v in VIEW_FILES:
    cols = [c for c in all_cols if c not in views[v]]
    rows.append(evaluate(f"All minus {VIEW_LABELS[v]}", cols)[0])

results = pd.DataFrame(rows)
results.round(4).to_csv("results/view_comparison.csv", index=False)

# ---- 4. Which views does the final model rely on? (shuffle a whole view at once) ----
rng = np.random.default_rng(SEED)
sample = test.sample(min(60_000, len(test)), random_state=SEED)
base = average_precision_score(sample.is_fake, final_model.predict_proba(sample[all_cols])[:, 1])
imp = []
for v in views:
    drops = []
    for _ in range(3):
        shuffled = sample[all_cols].copy()
        perm = rng.permutation(len(shuffled))
        shuffled[views[v]] = shuffled[views[v]].to_numpy()[perm]
        drops.append(base - average_precision_score(sample.is_fake, final_model.predict_proba(shuffled)[:, 1]))
    imp.append({"view": VIEW_LABELS[v], "pr_auc_drop": float(np.mean(drops))})
imp = pd.DataFrame(imp).sort_values("pr_auc_drop", ascending=False)
imp.round(4).to_csv("results/view_importance.csv", index=False)
print("\nDrop in test PR-AUC when a view is shuffled (bigger = model relies on it more):")
print(imp.round(3).to_string(index=False))

# ---- 5. Main results chart (single views vs. combined) ----
order = [VIEW_LABELS[v] for v in views] + ["All views"]
plot = results[(results.model == "trees") & results.setup.isin(order)].set_index("setup").loc[order[::-1]]
fig, ax = plt.subplots(figsize=(7, 3.8))
colors = ["#222222" if s == "All views" else "#9a9a9a" for s in plot.index]
ax.barh(plot.index, plot.f1, color=colors)
for y, f in enumerate(plot.f1):
    ax.text(f + 0.005, y, f"{f:.3f}", va="center", fontsize=9)
ax.set(xlabel="F1 on held-out test reviewers", title="Fake-review detection: each view vs. all combined",
       xlim=(0, max(plot.f1) * 1.15))
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
plt.tight_layout(); plt.savefig("figures/f1_by_view.png", dpi=150); plt.close()

# ---- 6. Save test predictions for the demo ----
pd.DataFrame({"review_id": test.review_id.to_numpy(), "score": final_scores,
              "flagged": (final_scores >= final_thr).astype(int), "is_fake": test.is_fake.to_numpy()}
             ).to_parquet("data/predictions.parquet", index=False)
log("Saved results/view_comparison.csv, results/view_importance.csv, figures/f1_by_view.png, data/predictions.parquet")
