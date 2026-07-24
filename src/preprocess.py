import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

LEAKAGE_PATTERNS = [
    r'^[A-Z][A-Za-z\.,\s]+\(Reuters\)\s*-\s*',  
    r'\(reuters\)',
    r'reuters',
    r'21st century wire',
    r'getty images',
    r'featured image',
    r'image via',
]

def strip_leakage(text):
    for pattern in LEAKAGE_PATTERNS:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    return text

def clean_text(text):
    text = str(text)
    text = strip_leakage(text)
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

if __name__ == "__main__":
    df = pd.read_csv("data/processed/combined.csv")
    df["clean_text"] = (df["title"].fillna('') + " " + df["text"].fillna('')).apply(clean_text)
    df.to_csv("data/processed/cleaned.csv", index=False)
    print("Preprocessing complete.")
    print(df[["clean_text"]].head())