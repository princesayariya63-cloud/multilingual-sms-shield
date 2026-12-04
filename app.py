import streamlit as st
import joblib
import os

st.set_page_config(page_title="Multilingual SMS Shield", page_icon="🛡️")
st.title("🛡️ Multilingual SMS Shield")
st.write("SMS paste karo ane spam che ke nahi te check karo.")

@st.cache_resource
def load_model():
    if os.path.exists("model.pkl") and os.path.exists("vectorizer.pkl"):
        return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")
    return None, None

model, vectorizer = load_model()

if model is None:
    st.error("model.pkl ane vectorizer.pkl repo ma upload karo.")
    st.stop()

sms = st.text_area("SMS message lakho:", height=150)

if st.button("Check karo"):
    if sms.strip() == "":
        st.warning("Pehla message lakho.")
    else:
        X = vectorizer.transform([sms])
        pred = model.predict(X)[0]
        if hasattr(model, "predict_proba"):
            conf = model.predict_proba(X).max() * 100
        else:
            conf = None
        is_spam = str(pred).lower() in ["1", "spam"]
        if is_spam:
            st.error("🚨 Spam / Scam message")
        else:
            st.success("✅ Legitimate message")
        if conf:
            st.caption(f"Confidence: {conf:.1f}%")
