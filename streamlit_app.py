import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )

sentiment_pipeline = load_model()

st.title("🐦 Twitter Sentiment Analysis")
st.write("Analyze tweet sentiment using pretrained RoBERTa model")

text = st.text_area("Enter your tweet")

if st.button("Analyze Sentiment"):
    if text.strip() == "":
        st.warning("Please enter text")
    else:
        # Force probability output correctly
        results = sentiment_pipeline(text, top_k=None)

        st.subheader("Prediction Breakdown")

        for item in results:
            label = item["label"].capitalize()
            score = round(item["score"] * 100, 2)

            st.write(f"{label}: {score}%")
            st.progress(float(item["score"]))

        predicted = max(results, key=lambda x: x["score"])
        st.success(f"Final Sentiment: {predicted['label'].capitalize()}")