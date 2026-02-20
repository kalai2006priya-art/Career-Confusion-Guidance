import joblib

# Load saved model
model = joblib.load("career_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("===== Career Confusion Category Detector =====")

while True:
    text = input("\nEnter a student post (type 'exit' to stop): ")

    if text.lower() == "exit":
        break

    if text.strip() == "":
        print("Please enter some text.")
        continue

    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    probability = max(model.predict_proba(text_vec)[0])

    print(f"\nDetected Type: {prediction}")
    print(f"Confidence Level: {round(probability * 100, 2)}%")
