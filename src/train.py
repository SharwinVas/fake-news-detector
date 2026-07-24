import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the saved train/test split
X_train_tfidf, X_test_tfidf, y_train, y_test = joblib.load("models/split_data.pkl")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=20, min_samples_leaf=5)
}

results = {}
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"\n{name} — Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"\nBest model: {best_model_name} ({results[best_model_name]:.4f})")

joblib.dump(best_model, "models/best_model.pkl", compress=9)