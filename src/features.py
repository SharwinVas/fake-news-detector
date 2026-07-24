import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib

df = pd.read_csv("data/processed/cleaned.csv")
X = df["clean_text"].fillna('')
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump((X_train_tfidf, X_test_tfidf, y_train, y_test), "models/split_data.pkl")

print("Feature extraction complete.")
print("Train shape:", X_train_tfidf.shape)
print("Test shape:", X_test_tfidf.shape)