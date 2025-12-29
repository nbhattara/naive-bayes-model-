"""
Spam Classifier using Naive Bayes
--------------------------------
- Accepts large text input
- Trains on sample data (can be replaced with CSV)
- Outputs SPAM or NOT SPAM
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# -----------------------------
# Training data 
# -----------------------------
texts = [
    "win money now click the link",
    "free prize claim immediately",
    "congratulations you won cash reward",
    "meeting scheduled tomorrow",
    "project discussion and updates",
    "please review the attached document"
]

labels = [
    1, 1, 1,   # determines spam 
    0, 0, 0    # not spam
]

# -----------------------------
# Vectorization 
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X = vectorizer.fit_transform(texts)

# -----------------------------
# Train model
# -----------------------------
model = MultinomialNB()
model.fit(X, labels)

# -----------------------------
# Prediction function
# -----------------------------
def classify_message(message: str):
    vector = vectorizer.transform([message])
    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0][1]

    if prediction == 1:
        return f"SPAM (confidence: {probability:.2f})"
    else:
        return f"NOT SPAM (confidence: {1 - probability:.2f})"

# -----------------------------
# User input
# -----------------------------
if __name__ == "__main__":
    print("Enter message (press Enter twice to finish):\n")

    lines = []
    while True:
        try:
            line = input()
            if line == "":
                break
            lines.append(line)
        except EOFError:
            break

    message = " ".join(lines)

    result = classify_message(message)
    print("\nResult:", result)
