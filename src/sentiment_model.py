import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def run():
    # Load datasets
    raw_df = pd.read_csv("data/Tweets.csv")
    clean_df = pd.read_csv("output/preprocessed_data.csv")

    # Merge
    df = raw_df.merge(clean_df, on="tweet_id")

    # 🔑 DROP empty / NaN cleaned_text rows
    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]

    X = df["cleaned_text"]
    y = df["airline_sentiment"]
    tweet_ids = df["tweet_id"]

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, tweet_ids, test_size=0.2, random_state=42
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Predictions
    y_pred = model.predict(X_test_vec)

    # Metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_score_macro": float(f1_score(y_test, y_pred, average="macro"))
    }

    # Save outputs
    joblib.dump(vectorizer, "output/tfidf_vectorizer.pkl")
    joblib.dump(model, "output/sentiment_model.pkl")

    with open("output/sentiment_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    predictions = pd.DataFrame({
        "tweet_id": id_test,
        "predicted_sentiment": y_pred
    })

    predictions.to_csv("output/sentiment_predictions.csv", index=False)

    print("✅ Sentiment model completed successfully.")

if __name__ == "__main__":
    run()
