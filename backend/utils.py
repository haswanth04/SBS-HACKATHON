import re, numpy as np, pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

GENERIC_PHRASES = [
    r"\bgreat product\b", r"\bhighly recommend\b", r"\bvalue for money\b",
    r"\bamazing\b", r"\bexcellent\b", r"\bfive stars\b", r"\bworks perfectly\b"
]

def style_features(text: str):
    t = text or ""
    words = re.findall(r"\b\w+\b", t)
    length = len(words)
    caps = sum(1 for ch in t if ch.isupper())
    letters = sum(1 for ch in t if ch.isalpha())
    caps_ratio = (caps / letters) if letters else 0
    exclaim = t.count("!")
    qmark = t.count("?")
    avg_word_len = np.mean([len(w) for w in words]) if words else 0
    return {
        "len": length,
        "caps_ratio": round(caps_ratio,3),
        "exclaim_count": exclaim,
        "question_count": qmark,
        "avg_word_len": round(avg_word_len,2),
    }

def generic_praise_flag(text: str):
    t = text.lower()
    return any(re.search(p, t) for p in GENERIC_PHRASES)

def burst_flags(df: pd.DataFrame, product_id: str, ts_col="timestamp", window_minutes=10, burst_thresh=5):
    sub = df[df["product_id"] == product_id].copy()
    if sub.empty or ts_col not in sub:
        return False, 0
    sub[ts_col] = pd.to_datetime(sub[ts_col], errors="coerce")
    sub = sub.sort_values(ts_col)
    counts = (sub.set_index(ts_col)
                 .assign(cnt=1)["cnt"]
                 .rolling(f"{window_minutes}min").sum())
    last_cnt = int(counts.iloc[-1]) if len(counts) else 0
    return last_cnt >= burst_thresh, last_cnt

def top_similar_indices(tfidf_matrix, idx, k=5, thresh=0.9):
    sims = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()
    order = np.argsort(-sims)
    ids = [int(i) for i in order[1:k+1] if sims[i] >= thresh]
    return ids
