import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from textblob import TextBlob
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

st.title(" MCA Feedback Analysis System - Demo")

uploaded_file = st.file_uploader("Upload Feedback CSV (with a 'feedback' column)", type=["csv"])
user_input = st.text_area("Or enter feedback comments here (one per line):")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
elif user_input.strip() != "":
    feedback_list = [line.strip() for line in user_input.split("\n") if line.strip()]
    df = pd.DataFrame(feedback_list, columns=["feedback"])
else:
    df = None

if df is not None:
    if 'feedback' not in df.columns:
        st.error("CSV must have a 'feedback' column or enter text manually!")
    else:
        st.success(f"Loaded {len(df)} feedback entries")

        def get_sentiment(text):
            return TextBlob(str(text)).sentiment.polarity

        df['sentiment'] = df['feedback'].apply(get_sentiment)
        df['sentiment_label'] = df['sentiment'].apply(
            lambda x: "Positive" if x > 0 else ("Negative" if x < 0 else "Neutral")
        )

        vectorized = df['feedback'].astype(str)
        tfidf = TfidfVectorizer(stop_words="english", max_features=200)
        X = tfidf.fit_transform(vectorized)
        kmeans = KMeans(n_clusters=3, random_state=42)
        df['cluster'] = kmeans.fit_predict(X)

        iso = IsolationForest(random_state=42, contamination=0.05)
        outliers = iso.fit_predict(X.toarray())
        df['outlier'] = outliers
        urgent_feedback = df[df['outlier'] == -1]['feedback']

        try:
            summary_text = " ".join(df['feedback'].astype(str).tolist())[:2000]
            summary = summarizer(summary_text, max_length=120, min_length=40, do_sample=False)[0]['summary_text']
        except Exception:
            summary = " Summarisation model too slow or text too long in demo. Try smaller dataset."

        st.subheader("1) Sentiment Distribution")
        st.bar_chart(df['sentiment_label'].value_counts())

        st.subheader("2) Word Cloud of Feedback")
        text = " ".join(df['feedback'].astype(str))
        wc = WordCloud(width=800, height=400, background_color="white").generate(text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)

        st.subheader("3) Feedback Clusters")
        st.write(df.groupby("cluster")['feedback'].apply(lambda x: list(x)[:5]))

        st.subheader("4) Urgent / Outlier Feedback")
        if len(urgent_feedback) > 0:
            st.warning("⚠️ Critical feedback detected")
            st.write(urgent_feedback.head(10))
        else:
            st.info("No urgent feedback detected")

        st.subheader("5) AI-Generated Summary")
        st.write(summary)
