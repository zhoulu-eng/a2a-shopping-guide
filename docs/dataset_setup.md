# Dataset Setup

## Dataset

This project uses the Amazon Shopping Queries Dataset / ESCI Dataset.

Official repository:
https://github.com/amazon-science/esci-data

The dataset is designed for product search relevance research.

Each query is associated with up to 40 candidate products and ESCI labels:

- E: Exact
- S: Substitute
- C: Complement
- I: Irrelevant

## MVP Scope

- Locale: English US
- Version: small_version

## Required Fields

- query
- query_id
- product_id
- product_locale
- esci_label
- split
- product_title
- product_description
- product_bullet_point
- product_brand
- product_color

## Data Leakage Rule

ESCI labels MUST NOT be used for online ranking or retrieval.

Allowed (offline only):
- Recall@K
- Precision@K
- MRR@K
- NDCG@K

Not allowed:
- using esci_label as ranking feature
- using esci_label in retrieval score
- using esci_label in guide explanations

## Data Directory

Raw data:
data/raw/

Processed data:
data/processed/

## Next Step

We will implement:
data_pipeline/inspect_data.py
