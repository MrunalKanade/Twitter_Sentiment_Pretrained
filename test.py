from transformers import pipeline
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

# Load pretrained Twitter sentiment model
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

def predict_sentiment(text):
    results = sentiment_pipeline(text)[0]
    
    return {
        "text": text,
        "sentiment": results["label"].capitalize(),
        "confidence": round(results["score"] * 100, 2)
    }
if __name__ == "__main__":
    while True:
        text = input("Enter tweet: ")
        output = predict_sentiment(text)
        print(output)