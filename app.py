from flask import Flask, render_template, request
import joblib
from src.preprocess import clean_text

app = Flask(__name__)

model = joblib.load("models/best_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    if request.method == "POST":
        user_text = request.form["news_text"]
        cleaned = clean_text(user_text)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        prediction = "Real News" if pred == 1 else "Fake News"
        confidence = round(max(prob) * 100, 2)
    return render_template("index.html", prediction=prediction, confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)