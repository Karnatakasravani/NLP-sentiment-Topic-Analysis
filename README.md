# Social Media Sentiment and Topic Analysis Platform

## Project Overview

This project implements a complete Natural Language Processing (NLP) pipeline to analyze social media text using:

- Sentiment Analysis (Supervised Learning)
- Topic Modeling using Latent Dirichlet Allocation (LDA)
- Interactive Dashboard using Streamlit
- Containerization using Docker

The system processes raw Twitter data, extracts meaningful insights, and presents them in an interactive web application. All required artifacts such as models, metrics, and visualizations are saved in the `output/` directory.

---

## Objective

The main objective of this project is to transform raw social media text into actionable insights by:

1. Cleaning and preprocessing tweet text
2. Training a sentiment classification model using TF-IDF and Logistic Regression
3. Discovering hidden topics using LDA
4. Visualizing results in a Streamlit dashboard
5. Ensuring reproducibility using Docker

---

## Dataset

The project uses the **Twitter US Airline Sentiment** dataset.

Important columns used:

- `tweet_id` – Unique tweet identifier
- `text` – Raw tweet text
- `airline_sentiment` – Target label for classification

---

## Project Structure

├── data/
│ └── Tweets.csv
├── output/
├── src/
│ ├── preprocess.py
│ ├── sentiment_model.py
│ └── topic_model.py
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── .env.example


---

## Technologies Used

- Python
- Pandas, NumPy
- NLTK, spaCy
- Scikit-learn
- pyLDAvis
- Plotly
- Streamlit
- Docker & Docker Compose

---

## Step 1 — Data Preprocessing

File: `src/preprocess.py`

- Removes URLs, mentions, hashtags, punctuation
- Converts text to lowercase
- Removes stopwords
- Performs lemmatization
- Saves cleaned data to:

output/preprocessed_data.csv


Columns:
- `tweet_id`
- `cleaned_text`

---

## Step 2 — Sentiment Classification

File: `src/sentiment_model.py`

- TF-IDF feature extraction
- Logistic Regression classifier
- Evaluation using Accuracy, Precision, Recall, F1-score (macro)
- Saves artifacts:

output/tfidf_vectorizer.pkl
output/sentiment_model.pkl
output/sentiment_metrics.json
output/sentiment_predictions.csv


---

## Step 3 — Topic Modeling

File: `src/topic_model.py`

- CountVectorizer for LDA input
- LDA with 5 topics
- Extracts top words per topic
- Generates interactive visualization

Saved artifacts:

output/lda_model.pkl
output/topics.json
output/lda_visualization.html


Note: Updated pyLDAvis API (`lda_model.prepare`) was used for compatibility with latest versions.

---

## Step 4 — Streamlit Dashboard

File: `app.py`

The dashboard displays:

- Sentiment model performance metrics
- Pie chart of sentiment distribution
- Top words from discovered topics
- Interactive LDA visualization

Run locally:

python -m streamlit run app.py


---

## Dockerized Execution

This project is fully containerized.

### Build and run:

docker-compose up --build


Open browser:

http://localhost:8501


---

## Output Directory Contents

After running the pipeline, the `output/` folder contains:

- preprocessed_data.csv
- tfidf_vectorizer.pkl
- sentiment_model.pkl
- sentiment_metrics.json
- sentiment_predictions.csv
- lda_model.pkl
- topics.json
- lda_visualization.html

---

## Model Notes

- Logistic Regression chosen as baseline for interpretability and speed
- TF-IDF used for efficient text vectorization
- LDA topics depend on preprocessing and were tuned with `n_components=5`
- Empty cleaned texts were removed to avoid TF-IDF errors (industry standard practice)

---

## Future Improvements

- Use BERT or LSTM for improved sentiment accuracy
- Use SHAP/LIME for model explainability
- Improve topic coherence with domain-specific stopwords

---

## Environment Variables

No environment variables are required. See `.env.example`.

---

## How Evaluators Can Test

1. Clone the repository
2. Ensure Docker Desktop is running
3. Run:

docker-compose up --build


4. Access the dashboard at `http://localhost:8501`

All required artifacts will be present in the `output/` directory.

---

## Conclusion

This project demonstrates a complete NLP workflow from raw text data to insightful visual analytics, following industry practices in modularity, reproducibility, and containerized deployment.
