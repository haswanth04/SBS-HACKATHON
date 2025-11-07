import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib
import os

os.makedirs("artifacts", exist_ok=True)

# 1) Load your CSV (adjust path if needed)
df = pd.read_csv(r"D:\SBS Hackathon\fake-review-detector\dataset\fake_reviews_dataset.csv")

 # <-- put file in data/ and rename

# 2) Map columns -> our schema
# text_  -> review_text
# label  -> y (CG=fake=1, otherwise real=0)
df = df.rename(columns={"text_": "review_text"})
df["review_text"] = df["review_text"].astype(str).fillna("")

df["label_fake"] = (df["label"].astype(str).str.upper() == "CG").astype(int)

# 3) Train/Val split
X = df["review_text"]
y = df["label_fake"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4) Pipeline: TFIDF + Logistic Regression
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=50000)),
    ("clf",   LogisticRegression(max_iter=200))
])

pipe.fit(Xtr, ytr)
print(classification_report(yte, pipe.predict(Xte)))

# 5) Save artifacts
tfidf = pipe.named_steps["tfidf"]
clf   = pipe.named_steps["clf"]
joblib.dump(tfidf, "artifacts/tfidf.joblib")
joblib.dump(clf,   "artifacts/clf.joblib")

print("Saved artifacts/tfidf.joblib and artifacts/clf.joblib")
