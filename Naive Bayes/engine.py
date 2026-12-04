
from flask import Flask, request, jsonify, send_file
from collections import defaultdict, Counter
import math
import re

app = Flask(__name__)

data = [
    ("win money now", "spam"),
    ("claim your free prize", "spam"),
    ("free offer limited time", "spam"),
    ("win a free gift", "spam"),
    ("meeting scheduled today", "ham"),
    ("lets discuss the project", "ham"),
    ("are you coming today", "ham"),
    ("project meeting tomorrow", "ham")
]

def tokenize(text):
    return re.findall(r'\b\w+\b', text.lower())

def train(data):
    docs = defaultdict(int)
    words = defaultdict(Counter)
    total = Counter()
    vocab = set()

    for text, label in data:
        tokens = tokenize(text)
        docs[label] += 1
        words[label].update(tokens)
        total[label] += len(tokens)
        vocab.update(tokens)

    return docs, words, total, vocab

def predict(text, model):
    docs, words, total, vocab = model
    tokens = tokenize(text)
    n = sum(docs.values())
    scores = {}

    for label in docs:
        score = math.log(docs[label] / n)

        for word in tokens:
            count = words[label][word]
            prob = (count + 1) / (total[label] + len(vocab))
            score += math.log(prob)

        scores[label] = score

    m = max(scores.values())
    probs = {
        label: math.exp(score - m)
        for label, score in scores.items()
    }

    s = sum(probs.values())
    probs = {
        label: round(value / s * 100, 2)
        for label, value in probs.items()
    }

    return max(probs, key=probs.get), probs

model = train(data)

@app.route("/")
def home():
    return send_file("index.html")

@app.route("/predict", methods=["POST"])
def classify():
    text = request.json["text"]
    label, probs = predict(text, model)

    return jsonify({
        "prediction": label,
        "probabilities": probs
    })

if __name__ == "__main__":
    app.run(debug=True)
