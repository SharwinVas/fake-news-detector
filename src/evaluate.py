import joblib
from sklearn.metrics import confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# Load saved data and model
X_train_tfidf, X_test_tfidf, y_train, y_test = joblib.load("models/split_data.pkl")
best_model = joblib.load("models/best_model.pkl")

preds = best_model.predict(X_test_tfidf)
probs = best_model.predict_proba(X_test_tfidf)[:, 1]

cm = confusion_matrix(y_test, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("models/confusion_matrix.png")
plt.show()

auc = roc_auc_score(y_test, probs)
print(f"ROC-AUC: {auc:.4f}")