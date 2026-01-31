import pandas as pd
import re
import nltk
import spacy
from nltk.corpus import stopwords

nlp = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)

    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if token.text not in stop_words and len(token.text) > 2
    ]
    return " ".join(tokens)

def run():
    df = pd.read_csv("data/Tweets.csv")
    df = df[["tweet_id", "text"]]
    df["cleaned_text"] = df["text"].apply(clean_text)

    output = df[["tweet_id", "cleaned_text"]]
    output.to_csv("output/preprocessed_data.csv", index=False)
    print("Saved: output/preprocessed_data.csv")

if __name__ == "__main__":
    run()
