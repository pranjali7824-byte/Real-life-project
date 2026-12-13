from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_PATH = Path("data/sample_jobs.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH).fillna("")
required = {"title", "description", "fraudulent"}
if not required.issubset(df.columns):
    raise ValueError(f"CSV must contain columns: {sorted(required)}")

df["text"] = df["title"].astype(str) + " " + df["description"].astype(str)
df["fraudulent"] = df["fraudulent"].astype(int)
if df["fraudulent"].nunique() != 2:
    raise ValueError("Training data must contain both labels: 0 and 1.")

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["fraudulent"], test_size=0.25, random_state=42, stratify=df["fraudulent"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000,
                              strip_accents="unicode", sublinear_tf=True)),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Test accuracy (small illustrative dataset; not a reliable real-world benchmark):", round(accuracy_score(y_test, pred), 3))
print("\nClassification report:\n", classification_report(y_test, pred, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

joblib.dump(model, MODEL_DIR / "fake_job_model.joblib")
print(f"\nSaved model to {MODEL_DIR / 'fake_job_model.joblib'}")
