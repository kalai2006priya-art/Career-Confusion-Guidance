from transformers import pipeline
import torch

print("Loading AI model... Please wait ⏳")

# Load pre-trained sentiment model
classifier = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")

print("Model Loaded Successfully ✅")

print("\n===== Career Confusion AI (BERT Version) =====")

while True:
    text = input("\nEnter a student post (type 'exit' to stop): ")

    if text.lower() == "exit":
        print("Exiting program...")
        break

    if text.strip() == "":
        print("Please enter some text.")
        continue

    result = classifier(text)[0]

    label = result['label']
    confidence = result['score']

    print(f"\nModel Label: {label}")
    print(f"Confidence Score: {round(confidence * 100, 2)}%")

    # Custom interpretation
    if label == "NEGATIVE":
        print("Detected Type: Likely Career Confusion / Stress ⚠")
    else:
        print("Detected Type: Not Confused / Neutral 👍")
