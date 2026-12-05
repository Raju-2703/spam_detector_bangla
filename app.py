"""Streamlit Spam Detector App.  Run locally:  streamlit run app.py"""
import os
import pickle

import joblib
import streamlit as st

from scratch_nb import clean_text

st.set_page_config(page_title="Spam Detector App", page_icon="💬")

st.markdown("<h1 style='text-align:center; color:#1f77b4;'>💬 Spam Detector App</h1>",
            unsafe_allow_html=True)
st.markdown(
    "<h4 style='text-align:center; color:gray;'>🔐 Detect whether your message is "
    "<span style='color:green;'>Not Spam</span> or "
    "<span style='color:red;'>Spam</span></h4>",
    unsafe_allow_html=True)
st.divider()


def _load():
    sk = joblib.load("sk_nb.joblib")
    with open("scratch_nb.pkl", "rb") as f:
        scratch = pickle.load(f)
    return sk, scratch


@st.cache_resource(show_spinner="Model ready hocche... (prothom bar kichu second lagbe)")
def load_models():
    try:
        return _load()
    except Exception:            # files missing or made by a different sklearn version
        import train
        train.main("spam.csv", "bangla_sample.csv")   # trains + saves the model files
        return _load()


sk_model, scratch_model = load_models()

msg = st.text_input("📩 Enter your suspicious message below:",
                    placeholder="e.g. Hello! You win a lottery")

if st.button("🔍 Check Message"):
    if not msg.strip():
        st.warning("Age ekta message likho.")
    else:
        clean = clean_text(msg)
        p = scratch_model.predict_proba_spam(clean)
        if p >= 0.5:
            st.error(f"🚨 Spam message  (confidence: {p:.1%})")
        else:
            st.success(f"✅ Not Spam  (spam probability: {p:.1%})")
        st.progress(float(p))

        with st.expander("🧠 Keno ei result? (word-wise explanation)"):
            exp = scratch_model.explain(clean)
            if exp:
                for w, s in exp:
                    tag = "🔴 spam-er dike" if s > 0 else "🟢 not-spam-er dike"
                    st.write(f"**{w}** → {tag} ({s:+.2f})")
            else:
                st.info("Ei message-er kono shobdo model-er vocabulary-te nai.")
