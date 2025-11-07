from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import pandas as pd, io, numpy as np, time, joblib, os
from sklearn.feature_extraction.text import TfidfVectorizer
from .utils import style_features, generic_praise_flag, burst_flags, top_similar_indices
from google import genai
from dotenv import load_dotenv

load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None

app = FastAPI()
EXPLAIN_DB = {}

# ---- load trained artifacts (mandatory now)
try:
    TFIDF = joblib.load("artifacts/tfidf.joblib")
    CLF   = joblib.load("artifacts/clf.joblib")
except Exception as e:
    TFIDF, CLF = None, None
    print("WARNING: artifacts not found. Train first. ->", e)

# Map your dataset columns to our internal schema
def normalize_and_enrich(df: pd.DataFrame) -> pd.DataFrame:
    # Map text_ -> review_text
    if "text_" not in df.columns:
        raise HTTPException(400, "Expected column 'text_' not found")
    out = df.rename(columns={"text_": "review_text"}).copy()
    out["review_text"] = out["review_text"].astype(str).fillna("")

    # product grouping: use category as product_id
    if "category" in out.columns:
        out = out.rename(columns={"category": "product_id"})
    else:
        out["product_id"] = "unknown_product"

    # rating is optional meta
    if "rating" not in out.columns:
        out["rating"] = np.nan

    # generate review_id, user_id, timestamp (synthetic, but stable for session)
    out = out.reset_index(drop=True)
    out["review_id"] = out.index.astype(str)
    out["user_id"]   = "u_" + out.index.astype(str)
    # synthetic timestamps: base now, +i minutes (ISO format)
    base = pd.Timestamp.now().floor("min")
    out["timestamp"] = [base + pd.to_timedelta(int(i), unit="m") for i in out.index]

    # optional: if this dataset has label, keep it for reference
    if "label" in out.columns:
        out["label_fake"] = (out["label"].astype(str).str.upper() == "CG").astype(int)

    return out

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Upload .csv")
    if TFIDF is None or CLF is None:
        raise HTTPException(500, "Model artifacts missing. Train first.")

    df = pd.read_csv(io.BytesIO(await file.read()))
    df = normalize_and_enrich(df)

    # TF-IDF for probs + similarity
    X = TFIDF.transform(df["review_text"])
    clf_prob = CLF.predict_proba(X)[:, 1]  # probability of FAKE

    results = []
    EXPLAIN_DB.clear()

    for i, row in df.iterrows():
        rid = str(row["review_id"])
        text = row["review_text"]
        pid  = row["product_id"]

        sigs = []
        style = style_features(text)

        if generic_praise_flag(text): sigs.append("generic_praise")

        # product-level similarity (within same category/product_id)
        sub_idx = df.index[df["product_id"] == pid].tolist()
        similar_ids = []
        if len(sub_idx) > 1:
            pos = sub_idx.index(i)
            local = X[sub_idx]
            sim_idx = top_similar_indices(local, pos, k=5, thresh=0.9)
            similar_ids = [str(df.iloc[sub_idx[j]]["review_id"]) for j in sim_idx]
            if similar_ids: sigs.append("high_similarity_group")

        burst, burst_cnt = burst_flags(df, pid, ts_col="timestamp", window_minutes=10, burst_thresh=5)
        if burst: sigs.append("burst_timing")

        # Heuristic score
        h = 0.0
        if "generic_praise" in sigs:        h += 0.3
        if "high_similarity_group" in sigs: h += 0.4
        if "burst_timing" in sigs:          h += 0.3
        h = min(h, 0.95)

        # Fusion: 0.6 * ML + 0.4 * heuristic
        final_prob = float(0.6 * float(clf_prob[i]) + 0.4 * h)
        label = "fake" if final_prob >= 0.5 else "real"

        reason = []
        if "generic_praise" in sigs:        reason.append("text uses overly generic praise")
        if "high_similarity_group" in sigs: reason.append(f"very similar to {len(similar_ids)} other reviews")
        if "burst_timing" in sigs:          reason.append("posted during a burst window")
        if not reason:                      reason.append("no strong heuristic indicators; classification from ML probability")
        explanation = "; ".join(reason) + "."

        out = {
            "review_id": rid,
            "fake_prob": round(final_prob, 2),
            "label": label,
            "signals": sigs,
            "explanation": explanation,
            "similar_to": similar_ids[:5],
            "meta": style | {"rating": row.get("rating", None)}
        }
        EXPLAIN_DB[rid] = out
        results.append(out)

    return {"count": len(results), "results": results}

@app.get("/why")
def why(review_id: str):
    if review_id not in EXPLAIN_DB:
        raise HTTPException(404, "review_id not found in last analysis")
    info = EXPLAIN_DB[review_id]

    # If no Gemini key, return stored explanation
    if client is None:
        return {
            "review_id": review_id,
            "explanation": info["explanation"],
            "llm": False,
            **info
        }

    # ---- Software 3.0 Reasoning Prompt ----
    prompt = f"""
You are an intelligent AI reviewer acting as a transparency agent inside a Software 3.0 system. 
Your role is to provide clear, structured, and human-understandable reasoning for each prediction made 
by the Fake Review Detection Agent.

Analyze the following information:

Review Text Metadata: {info['meta']}
Detected Signals: {info['signals']}
Base Reasoning from Detection Layer: {info['explanation']}
Predicted Label: {info['label']} (probability = {info['fake_prob']})

Now craft a detailed explanation (around 200 words) in a professional tone suitable for 
technical documentation and ethical AI review logs.

Your explanation must include:
1. A short overview of what the system detected.
2. How each signal contributes to the decision.
3. The relationship between ML probability and heuristic reasoning.
4. A concluding statement describing confidence and possible next steps.

Format your final answer in **well-written paragraph form**, not bullet points.
"""

    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return {
            "review_id": review_id,
            "explanation": resp.text.strip(),
            "llm": True,
            **info
        }
    except Exception as e:
        # fallback
        return {
            "review_id": review_id,
            "explanation": info["explanation"],
            "llm": False,
            **info
        }
