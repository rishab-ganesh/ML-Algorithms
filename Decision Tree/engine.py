
from flask import Flask, request, jsonify
import numpy as np
app = Flask(__name__)
rng = np.random.default_rng(42)

x = np.vstack([
    rng.normal([-2, -2], 0.8, (60, 2)),
    rng.normal([2, 2], 0.8, (60, 2)),
    rng.normal([-2, 2], 0.8, (60, 2))
])
y = np.array([0]*60 + [1]*60 + [2]*60)

class Node:
    def __init__(self, value=None, feature=None, threshold=None, left=None, right=None):
        self.value = value
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def gini(self, y):
        if len(y) == 0:
            return 0
        counts = np.bincount(y)
        probs = counts / len(y)
        return 1 - np.sum(probs ** 2)

    def best_split(self, x, y):
        best_gain = 0
        best_feature = None
        best_threshold = None
        parent = self.gini(y)

        for feature in range(x.shape[1]):
            values = np.unique(x[:, feature])
            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                left = x[:, feature] <= threshold
                right = ~left

                if not np.any(left) or not np.any(right):
                    continue

                impurity = (
                    np.sum(left) / len(y) * self.gini(y[left]) +
                    np.sum(right) / len(y) * self.gini(y[right])
                )

                gain = parent - impurity

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def build(self, x, y, depth=0):
        if (depth >= self.max_depth or
            len(y) < self.min_samples_split or
            len(np.unique(y)) == 1):
            return Node(value=np.bincount(y).argmax())

        feature, threshold, gain = self.best_split(x, y)

        if feature is None:
            return Node(value=np.bincount(y).argmax())

        left = x[:, feature] <= threshold
        right = ~left

        return Node(
            feature=feature,
            threshold=threshold,
            left=self.build(x[left], y[left], depth + 1),
            right=self.build(x[right], y[right], depth + 1)
        )

    def fit(self, x, y):
        self.root = self.build(x, y)

    def predict_one(self, point):
        node = self.root

        while node.value is None:
            if point[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right

        return int(node.value)

    def predict(self, x):
        return np.array([self.predict_one(point) for point in x])

    def count_nodes(self, node=None):
        if node is None:
            node = self.root
        if node.value is not None:
            return 1
        return 1 + self.count_nodes(node.left) + self.count_nodes(node.right)

    def count_leaves(self, node=None):
        if node is None:
            node = self.root
        if node.value is not None:
            return 1
        return self.count_leaves(node.left) + self.count_leaves(node.right)


tree = None

@app.route("/")
def home():
    return app.send_static_file("index.html") if False else open("index.html").read()

@app.route("/train", methods=["POST"])
def train():
    global tree

    data = request.json
    depth = int(data.get("depth", 5))
    minimum = int(data.get("minimum", 2))

    tree = DecisionTree(depth, minimum)
    tree.fit(x, y)

    size = 80
    values = np.linspace(-4, 4, size)
    xx, yy = np.meshgrid(values, values)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    predictions = tree.predict(grid).reshape(size, size)

    return jsonify({
        "points": x.tolist(),
        "labels": y.tolist(),
        "grid": predictions.tolist(),
        "nodes": tree.count_nodes(),
        "leaves": tree.count_leaves()
    })

@app.route("/predict", methods=["POST"])
def predict():
    if tree is None:
        return jsonify({"error": "Train the tree first"}), 400

    point = np.array(request.json["point"])
    result = tree.predict_one(point)

    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True)
