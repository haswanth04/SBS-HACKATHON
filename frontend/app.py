import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="Fake Review Detection Agent", layout="wide")
st.title("🧠 Software 3.0 — Fake Review Detection Agent")

API_ANALYZE = "http://127.0.0.1:8000/analyze"
API_WHY     = "http://127.0.0.1:8000/why"

st.markdown(
"""
This application demonstrates a **Software 3.0 Agent** that combines  
**Machine Learning**, **Heuristic Reasoning**, and **Gemini Explainability**  
to detect fake or computer-generated product reviews.
"""
)

uploaded_file = st.file_uploader("📂 Upload a reviews CSV file", type=["csv"])

if uploaded_file:
    st.success(f"✅ File '{uploaded_file.name}' uploaded successfully")

col1, col2 = st.columns([1, 1])

with col1:
    if st.button("🔍 Analyze Reviews"):
        if not uploaded_file:
            st.warning("Please upload a CSV file first!")
        else:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
            with st.spinner("Analyzing reviews..."):
                res = requests.post(API_ANALYZE, files=files)
            if res.status_code == 200:
                st.session_state["results"] = res.json()["results"]
                df = pd.DataFrame(st.session_state["results"])
                st.subheader("📊 Analysis Results")
                st.dataframe(
                    df[["review_id", "fake_prob", "label", "signals", "explanation"]],
                    use_container_width=True
                )
                st.success("Analysis completed!")
            else:
                st.error(f"Error: {res.text}")

with col2:
    st.subheader("💬 Ask for Explanation")
    rid = st.text_input("Enter Review ID from the table:")
    if st.button("❓ Why is this review suspicious?"):
        if not rid.strip():
            st.warning("Please enter a Review ID")
        else:
            with st.spinner("Getting detailed reasoning from Gemini..."):
                resp = requests.get(API_WHY, params={"review_id": rid.strip()})
            if resp.status_code == 200:
                info = resp.json()
                st.markdown(f"### 🧩 Review ID: `{rid}`")
                st.markdown(f"**Label:** {info['label']} | **Probability:** {info['fake_prob']}")
                st.markdown(f"**Signals Detected:** {', '.join(info['signals']) if info['signals'] else 'None'}")
                st.markdown("---")
                st.subheader("🧠 Gemini Explanation")
                st.write(info["explanation"])
            else:
                st.error(f"Error: {resp.text}")

st.markdown("---")
st.caption("Built for AgenThink Hackathon 2025 — Software 3.0 Agent Architecture Demo")
