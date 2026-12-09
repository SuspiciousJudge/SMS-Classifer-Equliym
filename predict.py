"""
SMS Spam Detection - Inference Script
======================================
Loads the serialized pipeline (with optimized threshold) and predicts
whether a given SMS message is spam or ham.

Usage:
    python predict.py "Your SMS message here"
    python predict.py                          # interactive mode
"""

import sys
import os
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import TextFeatures  # noqa: E402 — needed for joblib deserialization


MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Run optimize.py first to generate the model.")
        sys.exit(1)
    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict):
        return artifact["pipeline"], artifact.get("threshold", 0.5)
    return artifact, 0.5


def predict(pipeline, threshold, message):
    if not isinstance(message, str):
        return {
            "error": f"Input must be a string, got {type(message).__name__}",
            "label": None,
            "probability_ham": None,
            "probability_spam": None,
        }

    if message.strip() == "":
        return {
            "error": "Empty input - cannot classify an empty message",
            "label": None,
            "probability_ham": None,
            "probability_spam": None,
        }

    proba = pipeline.predict_proba([message])[0]
    label = "spam" if proba[1] >= threshold else "ham"

    return {
        "error": None,
        "label": label,
        "probability_ham": round(float(proba[0]), 4),
        "probability_spam": round(float(proba[1]), 4),
    }


def main():
    pipeline, threshold = load_model()

    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
    else:
        print("SMS Spam Detector")
        print("-" * 40)
        message = input("Enter an SMS message: ")

    result = predict(pipeline, threshold, message)

    if result["error"]:
        print(f"\nError: {result['error']}")
        sys.exit(1)

    print(f"\nMessage:  \"{message}\"")
    print(f"Label:    {result['label'].upper()}")
    print(f"P(ham):   {result['probability_ham']}")
    print(f"P(spam):  {result['probability_spam']}")


if __name__ == "__main__":
    main()
