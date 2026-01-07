"""
Twitter Sentiment Analysis
Racist / Sexist Tweet Classification
Based on Analytics Vidhya Course
"""
# ===================== PATH CONFIGURATION ===================== #
import os

# Get project base directory (twitter-sentiment-analysis/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Define data and output directories
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
# =============================================================== #

# ==============================
# 1. IMPORT REQUIRED LIBRARIES
# ==============================

import pandas as pd
import numpy as np
import re

# NLP
import nltk
from nltk.stem.porter import PorterStemmer

# ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression

# Word2Vec
from gensim.models import Word2Vec

# XGBoost
from xgboost import XGBClassifier

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

# ==============================
# 2. LOAD DATASET
# ==============================

print("Loading datasets...")

train = pd.read_csv(os.path.join(DATA_DIR, "train_E6oV3lV.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "test_tweets_anuFYb8.csv"))


print("Train shape:", train.shape)
print("Test shape:", test.shape)

# ==============================
# 3. COMBINE TRAIN & TEST
# (for uniform text cleaning)
# ==============================

combi = pd.concat([train, test], ignore_index=True)


# ==============================
# 4. TEXT CLEANING
# ==============================

# ---- 4.1 Remove Twitter Handles (@user)
def remove_pattern(text, pattern):
    r = re.findall(pattern, text)
    for i in r:
        text = re.sub(i, "", text)
    return text

combi["tidy_tweet"] = np.vectorize(remove_pattern)(
    combi["tweet"], r"@[\w]*"
)

# ---- 4.2 Remove Special Characters, Numbers
combi["tidy_tweet"] = combi["tidy_tweet"].str.replace(
    "[^a-zA-Z#]", " ", regex=True
)

# ---- 4.3 Remove Short Words
combi["tidy_tweet"] = combi["tidy_tweet"].apply(
    lambda x: " ".join([w for w in x.split() if len(w) > 3])
)

# ---- 4.4 Tokenization & Stemming
tokenized_tweet = combi["tidy_tweet"].apply(lambda x: x.split())

stemmer = PorterStemmer()

tokenized_tweet = tokenized_tweet.apply(
    lambda x: [stemmer.stem(word) for word in x]
)

# Join tokens back
for i in range(len(tokenized_tweet)):
    tokenized_tweet[i] = " ".join(tokenized_tweet[i])

combi["tidy_tweet"] = tokenized_tweet

# ==============================
# 5. SPLIT BACK TRAIN & TEST
# ==============================

train_clean = combi[:len(train)]
test_clean = combi[len(train):]

# ==============================
# 6. FEATURE EXTRACTION
# ==============================

# ---------- TF-IDF FEATURES ----------
tfidf = TfidfVectorizer(max_features=1000)
tfidf_features = tfidf.fit_transform(train_clean["tidy_tweet"])

# ==============================
# 7. LOGISTIC REGRESSION MODEL
# ==============================

X_train, X_valid, y_train, y_valid = train_test_split(
    tfidf_features,
    train_clean["label"],
    test_size=0.3,
    random_state=42
)

lr = LogisticRegression()
lr.fit(X_train, y_train)

pred_prob = lr.predict_proba(X_valid)[:, 1]
pred_lr = (pred_prob >= 0.3).astype(int)

print("Logistic Regression F1 Score:",
      f1_score(y_valid, pred_lr))

# ==============================
# 8. WORD2VEC FEATURE CREATION
# ==============================

# Tokenize tweets
tokenized = train_clean["tidy_tweet"].apply(lambda x: x.split())

# Train Word2Vec model
w2v_model = Word2Vec(
    sentences=tokenized,
    vector_size=200,
    window=5,
    min_count=5,
    workers=4
)

# Function to create tweet vectors
def word_vector(tokens, size):
    vec = np.zeros(size).reshape((1, size))
    count = 0
    for word in tokens:
        try:
            vec += w2v_model.wv[word].reshape((1, size))
            count += 1
        except KeyError:
            continue
    if count != 0:
        vec /= count
    return vec

# Create Word2Vec feature matrix
wordvec_arrays = np.zeros((len(tokenized), 200))
for i in range(len(tokenized)):
    wordvec_arrays[i] = word_vector(tokenized[i], 200)

wordvec_df = pd.DataFrame(wordvec_arrays)

# ==============================
# 9. XGBOOST + WORD2VEC (BEST MODEL)
# ==============================

X_train, X_valid, y_train, y_valid = train_test_split(
    wordvec_df,
    train_clean["label"],
    test_size=0.3,
    random_state=42
)

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

pred_xgb = xgb.predict(X_valid)

print("XGBoost + Word2Vec F1 Score:",
      f1_score(y_valid, pred_xgb))

# ==============================
# 10. FINAL TEST PREDICTION
# ==============================

test_tokens = test_clean["tidy_tweet"].apply(lambda x: x.split())

test_vec = np.zeros((len(test_tokens), 200))

for i in range(len(test_tokens)):
    test_vec[i] = word_vector(test_tokens.iloc[i], 200)


test_pred = xgb.predict(test_vec)

# ==============================
# 11. CREATE SUBMISSION FILE
# ==============================

submission = pd.DataFrame()
submission["id"] = test["id"]
submission["label"] = test_pred

submission.to_csv(
    os.path.join(OUTPUT_DIR, "final_submission.csv"),
    index=False
)


print("\nSubmission file created: final_submission.csv")
print("Program completed successfully ✅")
