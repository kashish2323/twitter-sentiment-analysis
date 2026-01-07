# Twitter Sentiment Analysis 🐦📊

## 📌 Project Overview
This project implements an end-to-end Natural Language Processing (NLP) pipeline to classify tweets as **racist/sexist** or **non-racist/non-sexist**.

The project was completed as part of an **Analytics Vidhya Twitter Sentiment Analysis course**.

---

## 🎯 Problem Statement
Given a dataset of tweets, the task is to predict whether a tweet contains hate speech.

- **Label 1**: Racist / Sexist
- **Label 0**: Non-racist / Non-sexist

This is a **binary classification problem** with an **imbalanced dataset**.

---

## 🗂️ Project Structure
twitter-sentiment-analysis/
│
├── data/
│ ├── train_E6oV3lV.csv
│ ├── test_tweets_anuFYb8.csv
│ └── sample_submission_gfvA5FD.csv
│
├── src/
│ └── sentiment_analysis.py
│
├── outputs/
│ └── final_submission.csv
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE

---

## 🧠 Techniques Used
- Text preprocessing (cleaning, tokenization, stemming)
- Feature extraction:
  - Bag of Words
  - TF-IDF
  - Word2Vec
- Machine Learning models:
  - Logistic Regression
  - Support Vector Machine (SVM)
  - XGBoost

---

## 🏆 Best Result
- **Model**: XGBoost + Word2Vec
- **Metric**: F1-score
- **Score**: ~0.70

---

## 🚀 How to Run
```bash
pip install -r requirements.txt
python src/sentiment_analysis.py
