"""Train + compare spam models (English Kaggle data + Bangla/Banglish data).
Usage: python train.py [spam.csv] [bangla_sample.csv]"""
import pickle
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from scratch_nb import ScratchNaiveBayes, clean_text

TOKEN = r"[a-z\u0980-\u09ff]+"


def load_english(path):
    df = pd.read_csv(path, encoding="latin-1")
    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]]
    else:
        df = df.iloc[:, :2]
    df.columns = ["label", "text"]
    return df


def load_bangla(path):
    df = pd.read_csv(path, encoding="utf-8")[["label", "text"]]
    return df


def tfidf_pipe(clf):
    return Pipeline([("tfidf", TfidfVectorizer(token_pattern=TOKEN, ngram_range=(1, 2))),
                     ("clf", clf)])


MODELS = {
    "Scratch Naive Bayes": lambda: ScratchNaiveBayes(alpha=0.5),
    "Sklearn Naive Bayes": lambda: tfidf_pipe(MultinomialNB(alpha=0.1)),
    "Logistic Regression": lambda: tfidf_pipe(LogisticRegression(max_iter=1000)),
    "Linear SVM": lambda: tfidf_pipe(LinearSVC()),
}


def main(en_path="spam.csv", bn_path="bangla_sample.csv"):
    df = pd.concat([load_english(en_path), load_bangla(bn_path)], ignore_index=True)
    df = df.dropna().drop_duplicates()
    df["label"] = df["label"].astype(str).str.lower().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["clean"] = df["text"].apply(clean_text)
    df = df[df["clean"].str.len() > 0]
    print(f"Total messages: {len(df)} | spam: {df['label'].sum()} ({df['label'].mean():.1%})")

    X, y = df["clean"].tolist(), df["label"].tolist()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    rows = []
    for name, make in MODELS.items():
        m = make().fit(X_tr, y_tr)
        p = list(m.predict(X_te))
        # 5-fold cross-validation (F1 of spam class)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv = []
        for a, b in skf.split(X, y):
            mm = make().fit([X[i] for i in a], [y[i] for i in a])
            cv.append(f1_score([y[i] for i in b], list(mm.predict([X[i] for i in b]))))
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_te, p),
                     "Precision": precision_score(y_te, p),
                     "Recall": recall_score(y_te, p),
                     "F1": f1_score(y_te, p),
                     "CV F1 (5-fold)": sum(cv) / len(cv)})
    res = pd.DataFrame(rows).round(4)
    print("\n", res.to_string(index=False))
    res.to_csv("model_comparison.csv", index=False)

    res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1"]].plot(
        kind="bar", figsize=(9, 5), ylim=(0.5, 1.02))
    plt.title("Spam detection - model comparison")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    print("\nSaved model_comparison.csv and model_comparison.png")

    # final models for the app (trained on all data)
    joblib.dump(MODELS["Sklearn Naive Bayes"]().fit(X, y), "sk_nb.joblib")
    with open("scratch_nb.pkl", "wb") as f:
        pickle.dump(MODELS["Scratch Naive Bayes"]().fit(X, y), f)
    print("Saved sk_nb.joblib and scratch_nb.pkl (used by app.py)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
