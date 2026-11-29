# Mining Fake Reviews Across Five Data Views

SI 671 Data Mining final project · Philip Stafie · December 2026

Detects fake reviews in YelpZip by looking at the same reviews five ways, one per course topic: itemsets, vectors, sequences, time series, and networks. It then tests how far a detector trained on Yelp transfers to Amazon Reviews 2023 (Video Games).

## Results

| Setup | Test F1 |
| --- | --- |
| Star rating only (baseline) | 0.279 |
| Best single view (networks) | 0.417 |
| **All five views combined** | **0.460** (precision 36.6%, recall 61.9%) |

Behavioral views (networks, time series) carry most of the signal; text-based views add little. On Amazon, flagged reviews were significantly less often judged genuine in 200 blind hand labels (50% vs. 74%, p < 0.001), but the fake rate among them was not significantly higher (7.4% vs. 5.1%, p = 0.43). Full details are in the report.

## Setup

Python 3.10+ (tested on Ubuntu 24.04 under WSL).

```bash
git clone https://github.com/pstafie/SI671.git
cd SI671
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The datasets are not in this repository (they are large and come from their own sources). Download them as follows.

**YelpZip** (Rayana & Akoglu, KDD 2015): put these files in `data/raw/`:

| File | Needed? | What it holds |
| --- | --- | --- |
| `metadata` | Yes | reviewer, restaurant, rating, label (-1 = filtered/fake, 1 = real), date |
| `reviewContent` | Yes | review text |
| `productIdMapping` | Optional | restaurant names, shown in the demo app |

- Public mirror (Google Drive): https://drive.google.com/drive/folders/16A3lqy53BdCr-K70NnOgb205SruxIcub
- Original source: https://odds.cs.stonybrook.edu/?p=565 (labeled data by email request to the authors)

**Amazon Reviews 2023, Video Games** (Hou et al., 2024): only needed for the transfer test. About 2.5 GB.

```bash
mkdir -p data_amazon/raw
wget -O data_amazon/raw/Video_Games.jsonl "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Video_Games.jsonl"
```

## Run order

Each step writes its output to `data/`, which later steps read. Run them in this order (about 15 minutes in total on a laptop).

```bash
python src/load_yelpzip.py --metadata data/raw/metadata --reviews data/raw/reviewContent
python src/eda.py            # exploratory charts -> figures/
python src/timeseries.py     # L6: bursts, rating deviation, DTW shapes
python src/sequences.py      # L5: shingling, Jaccard, MinHash/LSH, edit distance
python src/itemsets.py       # L3: Apriori reviewer groups
python src/network.py        # L7: PageRank, TrustRank-style trust, Louvain (run after itemsets.py)
python src/vectors.py        # L4: bag of words, SVD, kNN (~5 min)
python src/combine.py        # combined detector -> results/, figures/f1_by_view.png, data/predictions.parquet
```

Amazon transfer test (after the YelpZip steps):

```bash
python src/amazon_prepare.py --input data_amazon/raw/Video_Games.jsonl
for s in timeseries sequences itemsets network; do DATA_DIR=data_amazon FIG_DIR=figures_amazon python src/$s.py || break; done
python src/amazon_transfer.py    # writes the blind labeling sheet labeling/amazon_labeling.xlsx
python src/amazon_evaluate.py    # scores the hand labels
```

The hand labels used in the report are already in `labeling/`, so `amazon_evaluate.py` reproduces the reported results without relabeling.

## Running the demo

The demo app reads the files the pipeline creates, so run the steps above first (at least through `combine.py`).

```bash
streamlit run app.py
```

Then open http://localhost:8501. Pages: overview of results, flagged test reviews with the signals behind each, Apriori review rings, and the Amazon labeling results.

## Layout

| Path | What it holds |
| --- | --- |
| `src/load_yelpzip.py` | Joins metadata and text, labels fake = 1, splits train/test by reviewer |
| `src/eda.py` | First look: ratings, volume over time, reviewer activity by label |
| `src/itemsets.py` | Apriori reviewer groups over restaurant-month transactions (L3) |
| `src/vectors.py` | Bag of words, SVD, kNN with cosine similarity (L4) |
| `src/sequences.py` | Shingling, Jaccard, MinHash/LSH, edit distance (L5) |
| `src/timeseries.py` | Burst detection, rating deviation, DTW burst shapes (L6) |
| `src/network.py` | PageRank, TrustRank-style Personalized PageRank, Louvain communities (L7) |
| `src/combine.py` | All views combined; single-view and leave-one-out comparisons |
| `src/amazon_*.py` | Transfer test on Amazon: prepare, score + blind labeling sheet, evaluate |
| `app.py` | Streamlit demo |
| `results/` | Comparison tables from `combine.py` |
| `figures/`, `figures_amazon/` | Charts used in the report and poster |
| `labeling/` | Blind Amazon labeling sheet with hand labels, and its answer key |

Each view writes `data/features/<view>.parquet`, one row per `review_id`.

## Notes

- Labels are Yelp's own filter decisions, so the detector learns to reproduce that filter; scores measure agreement with it, not absolute truth.
- Results can differ by up to about 0.003 F1 between machines (floating-point differences in kNN); the ranking of views is stable.
