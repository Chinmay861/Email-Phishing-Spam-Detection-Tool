"""
model_spam.py — train or load simple spam detector
"""

import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib


def train(input_csv: str, save_path: str = None):
    df = pd.read_csv(input_csv)
    X = df["text"].astype(str)
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = make_pipeline(
        TfidfVectorizer(max_features=20000, ngram_range=(1, 2)),
        LogisticRegression(max_iter=1000)
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    print(classification_report(y_test, preds))

    if save_path:
        joblib.dump(pipe, save_path)
        print(f"✅ Saved model to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", help="CSV file with columns text,label")
    parser.add_argument("--save", help="path to save model (pkl)")
    args = parser.parse_args()

    train(args.train, args.save)
