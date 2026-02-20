import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Dataset with reasons
data = {
    "text": [
        "My parents are forcing me to take engineering",
        "I feel pressured by my family",
        "I doubt my abilities",
        "I feel I am not good enough",
        "I am confused about my passion",
        "I don't know what I really like",
        "I am confident about my choice",
        "I feel motivated and positive"
    ],
    "label": [
        "Parents Pressure",
        "Parents Pressure",
        "Self Doubt",
        "Self Doubt",
        "Passion Confusion",
        "Passion Confusion",
        "Confidence",
        "Motivation"
    ]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])

model = LogisticRegression(max_iter=1000)
model.fit(X, df["label"])

joblib.dump((model, vectorizer), "career_model.pkl")

print("✅ Model trained with reason detection!")
