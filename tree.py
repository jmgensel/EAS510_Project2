# AI Disclosure: Used AI to assist coding throughout this file.
import math
import random
from dataclasses import dataclass

TARGET = "at_risk_flag"
MAX_DEPTH = 8               # Maximum depth of any tree
TREES = 30                  # Size of a forest

@dataclass
class Node:
    value: float
    feature: int = None
    threshold: float = None
    left: object = None
    right: object = None

    @property
    def is_leaf(self):
        return self.feature is None

# Gets keys from processed data.
def get_features(data):
    if not data:
        raise ValueError("Training data is empty.")
    return [key for key in data[0] if key != TARGET]

# Returns a specific value from a row
def get_value(row, feature):
    value = row.get(feature)
    if value is None: return 0.0
    return float(value)

# Basic sigmoid implementation
def sigmoid(value):
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)

# One tree of several nodes.
class DecisionTree:

    def __init__(
            self,
            task="classification",
            max_depth=MAX_DEPTH,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            max_thresholds=16,
            seed=None
    ):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_thresholds = max_thresholds
        self.random = random.Random(seed)

        self.features = None
        self.root = None

    def fit(self, data, features=None):
        if not data:
            raise ValueError("Cannot train a tree on empty data.")

        self.features = features if features is not None else get_features(data)

        X = [
            [get_value(row, feature) for feature in self.features]
            for row in data
        ]

        if self.task == "classification":
            y = [float(row[TARGET]) for row in data]
        else:
            y = [float(row) for row in data]

        indices = list(range(len(data)))

        self.root = self.build(X, y, indices, 0)
        return self

    def leafValue(self, y, indices):
        if self.task == "classification":
            return sum(y[i] for i in indices) / len(indices)

        return sum(y[i] for i in indices) / len(indices)

    def impurity(self, y, indices):
        n = len(indices)

        if n == 0:
            return 0.0

        if self.task == "classification":
            positives = sum(y[i] for i in indices)
            p = positives / n
            return 2.0 * p * (1.0 - p)

        mean = sum(y[i] for i in indices) / n
        return sum(
            (y[i] - mean) ** 2 for i in indices
        ) / n

    def featureCount(self):
        total = len(self.features)

        if self.max_features == "sqrt":
            return max(1, int(math.sqrt(total)))

        if self.max_features == "log2":
            return max(1, int(math.log2(total)))

        if isinstance(self.max_features, int):
            return min(total, max(1, self.max_features))

        return total

    def thresholds(self, values):
        unique = sorted(set(values))

        if len(unique) < 2:
            return []

        # Midpoints between distinct values.
        candidates = [
            (unique[i] + unique[i + 1]) / 2.0
            for i in range(len(unique) - 1)
        ]

        if len(candidates) <= self.max_thresholds:
            return candidates

        # Sample evenly spaced candidate thresholds.
        count = self.max_thresholds
        selected = []

        for i in range(count):
            index = round(
                i * (len(candidates) - 1) / (count - 1)
            )
            selected.append(candidates[index])

        return sorted(set(selected))

    def bestSplit(self, X, y, indices):
        best_feature = None
        best_threshold = None
        best_gain = 0.0

        parent_impurity = self.impurity(y, indices)
        feature_indices = list(range(len(self.features)))

        count = self.featureCount()

        if count < len(feature_indices):
            feature_indices = self.random.sample(
                feature_indices, count
            )

        for feature_index in feature_indices:
            values = [X[i][feature_index] for i in indices]
            thresholds = self.thresholds(values)

            for threshold in thresholds:
                left = [
                    i for i in indices
                    if X[i][feature_index] <= threshold
                ]

                right = [
                    i for i in indices
                    if X[i][feature_index] > threshold
                ]

                if (
                        len(left) < self.min_samples_leaf
                        or len(right) < self.min_samples_leaf
                ):
                    continue

                left_impurity = self.impurity(y, left)
                right_impurity = self.impurity(y, right)

                weighted_impurity = (
                        len(left) / len(indices) * left_impurity
                        + len(right) / len(indices) * right_impurity
                )

                gain = parent_impurity - weighted_impurity

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_index
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def build(self, X, y, indices, depth):
        value = self.leafValue(y, indices)

        if (
                depth >= self.max_depth
                or len(indices) < self.min_samples_split
        ):
            return Node(value)

        feature, threshold, gain = self.bestSplit(
            X, y, indices
        )

        if feature is None or gain <= 0:
            return Node(value)

        left_indices = [
            i for i in indices
            if X[i][feature] <= threshold
        ]

        right_indices = [
            i for i in indices
            if X[i][feature] > threshold
        ]

        if not left_indices or not right_indices:
            return Node(value)

        left_node = self.build(
            X, y, left_indices, depth + 1
        )

        right_node = self.build(
            X, y, right_indices, depth + 1
        )

        return Node(
            value=value,
            feature=feature,
            threshold=threshold,
            left=left_node,
            right=right_node
        )

    def predict_one(self, row):
        node = self.root

        while not node.is_leaf:
            value = get_value(
                row, self.features[node.feature]
            )

            if value <= node.threshold:
                node = node.left
            else:
                node = node.right

        return node.value

    def predict(self, data):
        return [self.predict_one(row) for row in data]


class RandomForest:

    def __init__(
            self,
            n_trees=TREES,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            max_thresholds=16,
            seed=None
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_thresholds = max_thresholds

        self.random = random.Random(seed)
        self.trees = []
        self.features = None

    def fit(self, data):
        if not data:
            raise ValueError("Cannot train a forest on empty data.")

        self.features = get_features(data)
        self.trees = []

        n = len(data)

        for i in range(self.n_trees):
            # Bootstrap sample: sample N rows with replacement.
            sample = [
                data[self.random.randrange(n)]
                for _ in range(n)
            ]

            tree = DecisionTree(
                task="classification",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                max_thresholds=self.max_thresholds,
                seed=self.random.randrange(1_000_000_000)
            )

            tree.fit(sample, self.features)
            self.trees.append(tree)
        return self

    def predict_scores(self, data):
        scores = []
        for row in data:
            probabilities = [
                tree.predict_one(row)
                for tree in self.trees
            ]

            scores.append(
                sum(probabilities) / len(probabilities)
            )
        return scores

    def predict(self, data, threshold=0.5):
        scores = self.predict_scores(data)
        return [
            1 if score >= threshold else 0
            for score in scores
        ]

def build_regression_tree(
        data,
        residuals,
        features,
        max_depth=2,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=None,
        max_thresholds=16,
        seed=None
):

    tree = DecisionTree(
        task="regression",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        max_thresholds=max_thresholds,
        seed=seed
    )
    tree.features = features
    X = [
        [get_value(row, feature) for feature in features]
        for row in data
    ]
    y = [float(value) for value in residuals]
    indices = list(range(len(data)))
    tree.root = tree.build(X, y, indices, 0)
    return tree