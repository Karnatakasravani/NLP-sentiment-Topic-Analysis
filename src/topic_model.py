import pandas as pd
import joblib
import json
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import pyLDAvis
import pyLDAvis.lda_model

def run():
    df = pd.read_csv("output/preprocessed_data.csv")

    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]

    vectorizer = CountVectorizer(
        max_df=0.95,
        min_df=10,
        stop_words="english"
    )

    X = vectorizer.fit_transform(df["cleaned_text"])

    lda_model = LatentDirichletAllocation(
        n_components=5,
        random_state=42
    )
    lda_model.fit(X)

    joblib.dump(lda_model, "output/lda_model.pkl")

    feature_names = vectorizer.get_feature_names_out()
    topics = {}

    for idx, topic in enumerate(lda_model.components_):
        topics[f"topic_{idx}"] = [
            feature_names[i] for i in topic.argsort()[-10:]
        ]

    with open("output/topics.json", "w") as f:
        json.dump(topics, f, indent=2)

    vis = pyLDAvis.lda_model.prepare(
        lda_model,
        X,
        vectorizer,
        mds="tsne"
    )
    pyLDAvis.save_html(vis, "output/lda_visualization.html")

    print("✅ Topic modeling completed successfully.")

if __name__ == "__main__":
    run()
