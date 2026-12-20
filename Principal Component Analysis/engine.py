
import numpy as np
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)

def pca(x, n):
    mean = np.mean(x, axis=0)
    x_centered = x - mean

    cov = np.cov(x_centered, rowvar=False)

    values, vectors = np.linalg.eigh(cov)

    idx = np.argsort(values)[::-1]
    values = values[idx]
    vectors = vectors[:, idx]

    components = vectors[:, :n]

    projected = x_centered @ components

    variance = values / np.sum(values)

    return projected, components, variance[:n], mean

@app.route("/")
def home():
    return send_file("index.html")

@app.route("/run", methods=["POST"])
def run():
    data = request.json

    np.random.seed(42)

    x = np.random.randn(100, 2)
    x[:, 1] = 0.8 * x[:, 0] + 0.3 * x[:, 1]

    n = int(data["n"])

    projected, components, variance, mean = pca(x, n)

    return jsonify({
        "original": x.tolist(),
        "projected": projected.tolist(),
        "components": components.tolist(),
        "variance": variance.tolist(),
        "mean": mean.tolist()
    })

if __name__ == "__main__":
    app.run(debug=True)
