"""
Sentiment Analysis module using a local HuggingFace model.

Uses a lightweight DistilBERT-based model that runs on CPU with no API key.
The model is downloaded once on first run and cached locally.
"""

from transformers import pipeline

class SentimentAnalyzer:
    def __init__(self, model_name="tabularisai/robust-sentiment-analysis"):
        """
        Initialize the sentiment analysis pipeline.
        
        Args:
            model_name: HuggingFace model identifier. Default is a lightweight
                        DistilBERT model fine-tuned for customer feedback (~260MB).
        """
        print(f"Loading sentiment analysis model '{model_name}'...")
        self.classifier = pipeline(
            "sentiment-analysis",
            model=model_name,
            device=-1,  # Force CPU (device=-1)
            truncation=True,
            max_length=512,
        )
        print("Sentiment model loaded successfully.")

    def analyze(self, text: str) -> dict:
        """
        Analyze the sentiment of the given text.
        
        Args:
            text: The user's message text.
        
        Returns:
            dict with keys:
                - "label": "positive", "negative", or "neutral"
                - "score": float confidence score (0.0 to 1.0)
        """
        if not text or not text.strip():
            return {"label": "neutral", "score": 0.5}

        try:
            result = self.classifier(text)[0]
            # Normalize label to lowercase
            label = result["label"].lower()
            score = round(result["score"], 4)
            return {"label": label, "score": score}
        except Exception as e:
            print(f"Sentiment analysis error: {e}")
            return {"label": "neutral", "score": 0.5}


if __name__ == "__main__":
    # Self-test
    analyzer = SentimentAnalyzer()
    
    test_cases = [
        "I love the new features, great work!",
        "My internet has been down for 3 days and nobody is helping me!",
        "I want to know my current balance.",
        "This is the worst service I have ever experienced!",
        "Thank you so much for resolving my issue quickly.",
        "How do I activate eSIM?",
    ]
    
    print("\n" + "=" * 60)
    print("Sentiment Analysis Test Results")
    print("=" * 60)
    for text in test_cases:
        result = analyzer.analyze(text)
        emoji = {"positive": "🟢", "negative": "🔴", "neutral": "🟡"}.get(result["label"], "⚪")
        print(f"\n{emoji} [{result['label'].upper():>8}] (score: {result['score']:.4f})")
        print(f"   \"{text}\"")
