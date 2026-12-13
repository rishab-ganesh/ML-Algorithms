
import numpy as np
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)

def train_svm(x, y, lr=0.001, c=1.0, epochs=1000):
    n, m = x.shape
    w = np.zeros(m)
    b = 0

    for _ in range(epochs):
        margins = y * (np.dot(x, w) + b)
        dw = w.copy()
        db = 0

        for i in range(n):
            if margins[i] < 1:
                dw -= c * y[i] * x[i]
                db -= c * y[i]

        dw /= n
        db /= n

        w -= lr * dw
        b -= lr * db

    return w, b

@app.route("/")
def home():
    return send_file("index.html")

@app.route("/train", methods=["POST"])
def train():
    data = request.json

    x = np.array(data["points"], dtype=float)
    y = np.array(data["labels"], dtype=float)

    y = np.where(y == 0, -1, 1)

    lr = float(data.get("lr", 0.001))
    c = float(data.get("c", 1.0))
    epochs = int(data.get("epochs", 1000))

    w, b = train_svm(x, y, lr, c, epochs)

    return jsonify({
        "w": w.tolist(),
        "b": float(b)
    })

if __name__ == "__main__":
    app.run(debug=True)
