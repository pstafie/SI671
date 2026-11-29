# Mining Fake Reviews Across Five Data Views

SI 671 final project (Philip Stafie). Detects fake reviews in YelpZip using itemsets, vectors, sequences, time series, and networks, then tests transfer to Amazon Reviews 2023 (Video Games).

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data

1. Download the YelpZip files `metadata` and `reviewContent` (Rayana & Akoglu, 2015) from the public mirror and put them in `data/raw/`.
2. Build the clean table:

```bash
python src/load_yelpzip.py --metadata data/raw/metadata --reviews data/raw/reviewContent
python src/eda.py
```

`data/` is not committed (see `.gitignore`).

## Run order

```bash
python src/load_yelpzip.py --metadata data/raw/metadata --reviews data/raw/reviewContent
python src/eda.py
python src/timeseries.py     # L6
python src/sequences.py      # L5
python src/itemsets.py       # L3
python src/network.py        # L7 (after itemsets.py)
python src/vectors.py        # L4 (~5 min)
python src/combine.py        # combined detector, results/ and figures/f1_by_view.png
streamlit run app.py         # demo
```

Amazon transfer test (Amazon Reviews 2023, Video Games):

```bash
python src/amazon_prepare.py --input data_amazon/raw/Video_Games.jsonl
for s in timeseries sequences itemsets network; do DATA_DIR=data_amazon FIG_DIR=figures_amazon python src/$s.py || break; done
python src/amazon_transfer.py    # writes labeling/amazon_labeling.xlsx (blind)
python src/amazon_evaluate.py    # after hand-labeling
```

## Layout

| Path | What it holds |
| --- | --- |
| `src/load_yelpzip.py` | Joins metadata and text, labels fake = 1, splits train/test by reviewer |
| `src/eda.py` | First look: ratings, volume over time, reviewer activity by label |
| `src/itemsets.py` | Apriori reviewer groups over restaurant-month transactions (L3) |
| `src/vectors.py` | Bag-of-words, SVD, kNN with cosine similarity (L4) |
| `src/sequences.py` | Shingling, Jaccard, MinHash/LSH, edit distance (L5) |
| `src/timeseries.py` | Burst detection, rating deviation, DTW burst shapes (L6) |
| `src/network.py` | PageRank, TrustRank-style Personalized PageRank, Louvain communities (L7) |
| `src/combine.py` | All views combined; single-view and leave-one-out comparisons |
| `src/amazon_*.py` | Transfer test on Amazon: prepare, score + blind labeling sheet, evaluate |
| `app.py` | Streamlit demo |

Each view writes `data/features/<view>.parquet` keyed by `review_id`.
