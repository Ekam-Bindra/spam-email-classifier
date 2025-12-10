import sys
import joblib

model = joblib.load("models/spam_classifier.joblib")
vectorizer = joblib.load("models/vectorizer.joblib")

if len(sys.argv) < 2:
    print("Usage: python predict.py \"your message here\"")
    sys.exit(1)

text = sys.argv[1]
vec = vectorizer.transform([text])
prediction = model.predict(vec)[0]

print(f"Input: {text}")
print(f"Prediction: {prediction.upper()}")