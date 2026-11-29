"""Score your hand labels: does the Yelp-trained detector transfer to Amazon?

Usage (after filling in labeling/amazon_labeling.xlsx and saving it):
    python src/amazon_evaluate.py

Reports, for flagged vs. unflagged reviews:
  - how many you labeled fake / real / unsure
  - fake rate among the ones you were sure about
  - precision of the flag (share of flagged reviews you judged fake)
  - a Fisher exact test: is the difference bigger than chance?
"""
import pandas as pd
from scipy.stats import fisher_exact

labels = pd.read_excel("labeling/amazon_labeling.xlsx", sheet_name="Label these")
labels = labels.rename(columns={"Item": "item", "YOUR LABEL": "label"})[["item", "label"]]
labels["label"] = labels["label"].astype(str).str.strip().str.lower().replace({"nan": ""})
key = pd.read_parquet("labeling/amazon_key.parquet")
d = key.merge(labels, on="item")

missing = (~d.label.isin(["fake", "real", "unsure"])).sum()
if missing:
    print(f"Warning: {missing} of {len(d)} reviews have no label yet; they are left out.\n")
d = d[d.label.isin(["fake", "real", "unsure"])]

counts = pd.crosstab(d.flagged.map({1: "flagged", 0: "not flagged"}), d.label)
print("Your labels by model decision:")
print(counts, "\n")

sure = d[d.label != "unsure"]
rate = sure.groupby("flagged").label.apply(lambda s: (s == "fake").mean())
print(f"Fake rate (excluding 'unsure'):  flagged {rate.get(1, float('nan')):.1%}   "
      f"not flagged {rate.get(0, float('nan')):.1%}")
print(f"Precision of the flag:           {rate.get(1, float('nan')):.1%} of flagged reviews judged fake")

table = pd.crosstab(sure.flagged, sure.label == "fake").reindex(index=[1, 0], columns=[True, False], fill_value=0)
odds, p = fisher_exact(table.to_numpy(), alternative="greater")
print(f"Fisher exact test (flagged more often fake?): odds ratio {odds:.2f}, one-sided p = {p:.4f}")
print("p < 0.05 means the difference is unlikely to be chance.")
