# Multilingual Intent + Sentiment Bot

multilingual intent classification + sentiment-based escalation.

## Features
- Fine-tune `xlm-roberta-base` for multilingual intent classification.
- Use a pretrained multilingual sentiment model to detect frustrated customers and auto-escalate.
- Streamlit demo for testing and demoing.
- Config-driven and modular (train/inference separation).

## Quickstart (local)
```bash
git clone <your-repo-url>
cd multilingual-intent-sentiment-bot
python -m venv .venv
.venv\\Scripts\\activate  # Windows PowerShell: use .venv\Scripts\Activate
pip install -r requirements.txt

# (1) Edit dataset in dataset/intents_multilingual.csv to add more examples
# (2) Train intent classifier (recommended on GPU)
python src/train_intent.py

# (3) Run Streamlit demo
streamlit run app.py
