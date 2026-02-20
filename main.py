print("NEW VERSION RUNNING")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# ===============================
# 1. Load Dataset
# ===============================
data = pd.read_csv("dataset/career_confusion.csv")

print("\nDataset Loaded Successfully!\n")
print(data.head())

# ===============================
# 2. Split Data
# ===============================
X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 3. Convert Text to Numbers
# ===============================
vectorizer = TfidfVectorizer(ngram_range=(1,2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ===============================
# 4. Train Model
# ===============================
model = LogisticRegression(max_iter=300)
model.fit(X_train_vec, y_train)

# ===============================
# 5. Evaluate Model
# ===============================
predictions = model.predict(X_test_vec)

print("\nModel Evaluation:\n")
print(classification_report(y_test, predictions))

# ===============================
# 6. Interactive Testing
# ===============================
print("\n===== Career Confusion AI System =====")

while True:
    user_input = input("\nEnter a student post (type 'exit' to stop): ")

    if user_input.lower() == "exit":
        print("Exiting Program...")
        break

    if user_input.strip() == "":
        print("Please enter valid text.")
        continue

    # Transform input
    input_vec = vectorizer.transform([user_input])

    # Predict class
    prediction = model.predict(input_vec)

    # Get confidence probability
    probabilities = model.predict_proba(input_vec)
    confidence = max(probabilities[0]) * 100

    print("\nDetected Type:", prediction[0])
    print(f"Confidence Level: {confidence:.2f}%")
