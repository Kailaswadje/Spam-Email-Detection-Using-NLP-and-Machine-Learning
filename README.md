# 📧 Spam Email Detection Using NLP and Machine Learning

A text classification pipeline that separates spam from legitimate email using natural language processing — from raw text cleaning through vectorisation to a trained, evaluated classifier.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Text%20Classification-green)
![scikit--learn](https://img.shields.io/badge/scikit--learn-Naive%20Bayes-F7931E?logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-Preprocessing-lightgrey)

---

## 📌 Problem Statement

Spam is more than an annoyance — it's a delivery channel for phishing and malware. This project builds a classifier that reads an email's text and predicts **spam or ham (legitimate)**, demonstrating the full NLP workflow used in production spam filters.

---

## 📊 Dataset

A labelled corpus of emails/messages with two classes:
- **Ham** — legitimate messages (majority class)
- **Spam** — unsolicited messages (minority class)

The class imbalance mirrors reality and shapes the evaluation strategy.

---

## 🔬 NLP Pipeline

```
Raw text ──► Lowercasing ──► Punctuation & special char removal
        ──► Tokenisation ──► Stopword removal ──► Stemming
        ──► Vectorisation (Bag of Words / TF-IDF)
        ──► Classifier ──► Spam / Ham
```

1. **Text preprocessing** — cleaning, tokenising, removing stopwords, stemming with NLTK
2. **Feature extraction** — CountVectorizer and TF-IDF comparison
3. **Model training** — Multinomial Naive Bayes (the classic spam-filtering workhorse), compared against alternatives
4. **Evaluation** — precision, recall, F1, and confusion matrix, with attention to the cost of false positives (real mail marked spam)

---

## 📈 Results

| Metric | Score |
|---|---|
| Accuracy | XX% |
| Precision (Spam) | XX% |
| Recall (Spam) | XX% |
| F1-Score | X.XX |

> In spam filtering, **precision matters enormously** — flagging a genuine email as spam (false positive) is worse than letting one spam through.

---

## 💡 Key Insights

- Spam has distinctive vocabulary — "free", "win", "urgent", "claim" — that vectorisation captures cleanly
- TF-IDF weighting typically edges out raw counts by down-weighting common words
- Naive Bayes remains remarkably strong for text despite its simplicity — fast to train and hard to beat as a baseline

---

## 🛠️ Tech Stack

Python · Pandas · NLTK · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook

---

## 🚀 How to Run

```bash
git clone https://github.com/Kailaswadje/Spam-Email-Detection-Using-NLP-and-Machine-Learning.git
cd Spam-Email-Detection-Using-NLP-and-Machine-Learning
pip install pandas numpy nltk scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

---

## 👤 Author

**Kailas Wadje** — MSc Data Science & AI, University of Liverpool
[GitHub](https://github.com/Kailaswadje) · [LinkedIn](https://www.linkedin.com/in/kwadaje/)

⭐ Star the repo if you found it useful!
