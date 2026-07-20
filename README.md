# Spam Email Detector — NLP Text Classification

An NLP classification pipeline that detects spam emails using **TF-IDF vectorization with bigrams** and two classic text classifiers — Multinomial Naive Bayes and Logistic Regression — on a dataset of **1,000 emails (412 spam / 588 ham)**.

## Objective

Build a complete, reusable text-classification pipeline: raw email text → feature engineering → TF-IDF vectorization → model training → evaluation. The pipeline demonstrates the standard workflow behind every production spam filter and is designed to be pointed at any labelled email corpus.

## Dataset

| Property | Detail |
|---|---|
| Records | 1,000 emails × 7 columns |
| Target | `Label` — 58.8% ham (588) / 41.2% spam (412) |
| Text features | Subject line + body keywords (combined into `Full_Text`) |
| Metadata | Word count, spam keyword count, email provider (Gmail 488, Outlook 308, Yahoo 204) |
| Data quality | No missing values, no duplicates |

> **Note on the data:** this is a *synthetic* dataset with cleanly separated vocabularies — ham emails contain 0 spam keywords on average versus 6.32 for spam. It is ideal for demonstrating the pipeline, but produces perfect scores by construction (see Results). For real-world benchmarking, the same notebook runs unchanged on corpora like the UCI SMS Spam Collection.

## Methodology

1. **EDA** — class balance, word-count distributions, spam-keyword density by label, provider breakdown
2. **Text Preparation** — combined `Subject` + `Body_Keywords` into a single text field; binary label encoding
3. **Vectorization** — `TfidfVectorizer` with **bigrams** (`ngram_range=(1,2)`), capped at the **500 most informative features** → a 1,000 × 500 sparse matrix capturing phrase-level patterns like "act now" and "claim prize"
4. **Train–Test Split** — 80/20 stratified (800 / 200)
5. **Models** — Multinomial Naive Bayes (`alpha=0.1`) and Logistic Regression, evaluated on accuracy, precision, recall, and F1

## Results

| Model | Test Acc | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 100% | 100% | 100% | 100% |
| Logistic Regression | 100% | 100% | 100% | 100% |

Both models achieve perfect classification on the 200-email test set (118 ham / 82 spam) — an expected outcome given the dataset's fully disjoint spam/ham vocabularies, and a useful sanity check that the pipeline is wired correctly. On real corpora, published baselines for this exact pipeline typically land in the 95–98% accuracy range.

## Why Naive Bayes for Spam?

- Handles high-dimensional sparse text features efficiently
- The feature-independence assumption fits bag-of-words representations well
- Trains in milliseconds — practical for continuous retraining as spam evolves
- **Recall is the metric that matters**: a missed spam email costs more than a false alarm sent to review

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` (TfidfVectorizer, MultinomialNB, LogisticRegression, metrics) · `seaborn` / `matplotlib`

## Repository Structure

```
├── Spam_Email_Detector_ML.ipynb   # Full pipeline notebook
├── spam_email_dataset.csv         # Dataset (1,000 emails)
└── README.md
```

## How to Run

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
jupyter notebook Spam_Email_Detector_ML.ipynb
```

## Future Work

- Benchmark on the UCI SMS Spam Collection (5,572 real messages) for credible real-world metrics
- Add SVM and gradient-boosted baselines
- Threshold tuning around recall for deployment scenarios

---

*Author: Kailas Wadje — MSc Data Science & AI, University of Liverpool*
