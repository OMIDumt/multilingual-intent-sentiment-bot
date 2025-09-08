# app.py
import streamlit as st
from src.inference import BotPredictor
from src.response_templates import TEMPLATES
import yaml

@st.cache_resource
def load_bot(cfg_path="configs.yaml"):
    return BotPredictor(cfg_path)

st.set_page_config(page_title="Multilingual Intent + Sentiment Bot", layout="centered")

st.title("🌐 Multilingual Intent + Sentiment Bot")
st.markdown("Demo: XLM-RoBERTa intent classification + multilingual sentiment detection. Use this to detect frustration and escalate.")

cfg_path = "configs.yaml"
bot = load_bot(cfg_path)

st.sidebar.header("Settings")
threshold = st.sidebar.slider("Sentiment escalation threshold", 0.5, 0.99, bot.threshold, 0.01)
st.sidebar.write("Adjust threshold to control how sensitive escalation is.")

user_input = st.text_area("Enter a customer message (any language):", height=120)

if st.button("Analyze"):
    if not user_input.strip():
        st.warning("Please enter a message.")
    else:
        # update threshold in runtime predictor
        bot.threshold = threshold
        out = bot.decide(user_input.strip())

        st.subheader("✅ Intent")
        st.write(f"**Predicted intent:** `{out['intent']['intent']}`")
        st.write(f"Confidence: {out['intent']['confidence']:.3f}")

        st.subheader("🧭 Sentiment")
        st.write(f"**Label:** {out['sentiment']['label']}")
        st.write(f"Confidence: {out['sentiment']['confidence']:.3f}")

        st.subheader("📊 Decision")
        if out["escalate"]:
            st.error("⚠️ Escalation recommended — route to human agent.")
            st.write("Suggested action: create ticket in Zendesk/Slack channel.")
        else:
            st.success("✅ No escalation. Generate bot reply or use templates below.")

        st.subheader("💬 Suggested Reply")
        intent_tag = out['intent']['intent']
        reply = TEMPLATES.get(intent_tag, "I'm here to help — can you clarify?")
        st.info(reply)

        st.subheader("🔬 Raw outputs")
        st.write(out)
