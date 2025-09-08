# src/inference.py
import yaml
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

def load_config(path="configs.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class BotPredictor:
    def __init__(self, cfg_path="configs.yaml"):
        self.cfg = load_config(cfg_path)
        # Intent model
        model_dir = self.cfg["model"]["intent"]
        self.intent_tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.intent_model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.intent_model.eval()
        # Sentiment pipeline (multilingual)
        # You may use a reliable multilingual sentiment model; here we use a generic pipeline:
        self.sentiment = pipeline("sentiment-analysis", model="cardiffnlp/twitter-xlm-roberta-base-sentiment") 
        # note: cardsfordnlp model may require internet; alternatives exist.
        self.labels = self.cfg["model"]["labels"]
        self.threshold = self.cfg["inference"]["sentiment_threshold"]

    def predict_intent(self, text: str):
        inputs = self.intent_tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=self.cfg["training"]["max_length"])
        with torch.no_grad():
            out = self.intent_model(**inputs)
        logits = out.logits[0].cpu().numpy()
        idx = int(logits.argmax())
        conf = float(torch.nn.functional.softmax(torch.tensor(logits), dim=0)[idx])
        return {"intent": self.labels[idx], "confidence": conf, "logits": logits.tolist()}

    def predict_sentiment(self, text: str):
        res = self.sentiment(text)[0]
        # label names may be model-specific; normalize
        label = res["label"]
        score = float(res["score"])
        # normalize label text to POSITIVE/NEGATIVE/NEUTRAL (depends on model)
        return {"label": label, "confidence": score}

    def decide(self, text: str):
        intent = self.predict_intent(text)
        sentiment = self.predict_sentiment(text)
        escalate = False
        if sentiment["label"].upper().startswith("NEG") and sentiment["confidence"] >= self.threshold:
            escalate = True
        return {"intent": intent, "sentiment": sentiment, "escalate": escalate}
