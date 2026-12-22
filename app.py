"""Streamlit app: Fake Job Offer Detector."""

import streamlit as st

from model import predict_offer

GENUINE_EXAMPLE = (
    "Hello, DataNest Analytics is hiring for the role of Data Analyst Intern "
    "in Bengaluru. Required skills: Python, SQL and Excel. The stipend is "
    "Rs 20,000 per month. Interested candidates can apply through our careers "
    "page. Shortlisted candidates will be contacted for an interview. "
    "For queries, write to careers@datanest.com."
)

SCAM_EXAMPLE = (
    "URGENT HIRING!! Work from home data entry job. Earn Rs 5,000 per day "
    "with just a mobile phone. No experience needed, no interview. Limited "
    "seats only! Pay registration fee of Rs 499 through UPI to confirm your "
    "seat. Fee is fully refundable with first salary. Contact on WhatsApp "
    "immediately."
)

st.set_page_config(page_title="Fake Job Offer Detector", page_icon="💼")
st.title("💼 Fake Job Offer Detector")
st.write(
    "Paste a job offer message (WhatsApp, SMS, email, LinkedIn) and the model "
    "checks whether it looks **genuine or fake**, with the warning signs found."
)
st.warning(
    "⚠️ Learning prototype. Never pay a registration fee for a job, and always "
    "verify the company on its official website before sharing documents."
)

if "message" not in st.session_state:
    st.session_state.message = ""

col1, col2 = st.columns(2)
if col1.button("Load genuine example"):
    st.session_state.message = GENUINE_EXAMPLE
if col2.button("Load scam example"):
    st.session_state.message = SCAM_EXAMPLE

message = st.text_area(
    "Job offer message",
    value=st.session_state.message,
    height=180,
    placeholder="Paste the full job message here...",
)

if st.button("Check this offer", type="primary"):
    if not message.strip():
        st.error("Please paste a job message first.")
    else:
        result = predict_offer(message)
        prob = result["fake_probability"]

        if result["is_fake"]:
            st.error(f"🚨 Prediction: **{result['label']}** — {result['risk_level']}")
        elif prob >= 0.45:
            st.warning(f"⚠️ Prediction: **{result['label']}** — {result['risk_level']}")
        else:
            st.success(f"✅ Prediction: **{result['label']}** — {result['risk_level']}")

        st.write(f"**Fake probability: {prob:.0%}**")
        st.progress(prob)

        if result["warning_signs"]:
            st.subheader("Warning signs found")
            for sign in result["warning_signs"]:
                st.write(f"- {sign}")
        else:
            st.write("No common warning signs found in this message.")

        st.subheader("Stay safe")
        st.write(
            "- Genuine companies **never** ask for a registration, training, or "
            "security fee.\n"
            "- Verify the job on the company's official careers page.\n"
            "- Check the recruiter's email domain — it should match the company.\n"
            "- Never share Aadhaar, PAN, bank details, or OTPs before verifying.\n"
            "- If it sounds too good to be true, it usually is."
        )
