import streamlit as st
import pandas as pd
import json
import plotly.express as px

st.set_page_config(page_title="Sentiment & Topic Analysis", layout="wide")

st.title("Social Media Sentiment and Topic Analysis Dashboard")

# ---------------------------
# Load Sentiment Metrics
# ---------------------------
st.header("Sentiment Model Performance")

with open("output/sentiment_metrics.json", "r") as f:
    metrics = json.load(f)

st.json(metrics)

# ---------------------------
# Sentiment Distribution
# ---------------------------
st.header("Sentiment Distribution")

pred_df = pd.read_csv("output/sentiment_predictions.csv")
sentiment_counts = pred_df["predicted_sentiment"].value_counts().reset_index()
sentiment_counts.columns = ["Sentiment", "Count"]

fig = px.pie(sentiment_counts, names="Sentiment", values="Count",
             title="Predicted Sentiment Distribution")
st.plotly_chart(fig)

# ---------------------------
# Topic Keywords
# ---------------------------
st.header("Discovered Topics")

with open("output/topics.json", "r") as f:
    topics = json.load(f)

for topic, words in topics.items():
    st.subheader(topic)
    st.write(", ".join(words))

# ---------------------------
# LDA Visualization
# ---------------------------
st.header("Interactive Topic Visualization")

with open("output/lda_visualization.html", "r", encoding="utf-8") as f:
    html_content = f.read()

st.components.v1.html(html_content, height=700, scrolling=True)
