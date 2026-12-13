import streamlit as st
import joblib
from pathlib import Path
import re

MODEL_PATH = Path("model/fake_job_model.joblib")
st.set_page_config(page_title="Fake Job & Internship Detector", page_icon="🛡️", layout="centered")

st.title("🛡️ Fake Job & Internship Detector")
st.write("Check a job or internship description for language patterns associated with recruitment scams.")
st.warning("Educational screening tool only. A prediction is not proof that a posting is genuine or fraudulent. Verify employers independently.")

if not MODEL_PATH.exists():
    st.error("Model not found. First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

title = st.text_input("Job / Internship title", placeholder="e.g. Python Developer Intern")
company = st.text_input("Company name (optional)", placeholder="Company or organization")
description = st.text_area("Paste the complete job description", height=220,
    placeholder="Include responsibilities, requirements, salary, application process, and contact details...")
if st.button("Analyze posting", type="primary", use_container_width=True):
    if len(description.strip()) < 30:
        st.error("Please enter a more complete description (at least 30 characters).")
    else:
        text = f"{title}. {company}. {description}"
        prediction = int(model.predict([text])[0])
        probabilities = model.predict_proba([text])[0]
        fraud_index = list(model.classes_).index(1)
        fraud_score = float(probabilities[fraud_index])
        if prediction == 1:
            st.error("⚠️ Potentially suspicious posting")
        else:
            st.success("✅ Lower-risk language pattern detected")
        st.metric("Model-estimated scam likelihood", f"{fraud_score:.1%}")
        st.progress(fraud_score)
        st.caption("This score reflects the model's learned patterns in its training data; it is not a verified probability of fraud.")

        text_lower = text.lower()
        checks = {
            "Upfront payment request": ["registration fee", "processing fee", "security deposit", "activation fee", "pay a", "transfer a fee"],
            "Unusually guaranteed selection or income": ["guaranteed selection", "guaranteed income", "no interview", "instant selection", "earn huge"],
            "Sensitive information request": ["bank details", "bank credentials", "otp", "one-time password", "bank account"],
            "Pressure / urgency": ["act now", "immediately", "urgent hiring", "limited seats"],
            "Unofficial communication": ["whatsapp", "personal gmail"]
        }
        found = [label for label, terms in checks.items() if any(term in text_lower for term in terms)]
        st.subheader("Text-based warning signs")
        if found:
            for item in found:
                st.write(f"• {item}")
        else:
            st.write("No common warning phrases were detected by the simple checklist.")
        st.info("Before applying: visit the company's official website independently, verify the recruiter’s email domain, never pay to get a job, and never share OTPs or banking passwords.")

with st.expander("How to use this tool responsibly"):
    st.write("The included sample dataset is small and illustrative. Replace it with a larger, properly labeled dataset (for example, the Employment Scam Aegean Dataset / EMSCAD) before drawing conclusions. Real scams may look professional, and legitimate postings can contain unusual wording.")
