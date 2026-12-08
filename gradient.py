import math
from helpers import evaluatePerformance, analyzePredictions
from tree import get_features, sigmoid, build_regression_tree

N_ESTIMATORS = 50
LEARNING_RATE = 0.1
TREE_DEPTH = 5
MIN_SAMPLES_LEAF = 5
RANDOM_SEED = 42
THRESHOLD = 0.1

class GradientBoosting:
    def __init__(
            self,
            n_estimators=N_ESTIMATORS,
            learning_rate=LEARNING_RATE,
            max_depth=TREE_DEPTH,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            seed=RANDOM_SEED
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.features = None
        self.initial_score = 0.0
        self.trees = []

    def fit(self, data):
        if not data:
            raise ValueError("Cannot train on empty data.")
        self.features = get_features(data)
        self.trees = []
        actual = [
            float(row["at_risk_flag"])
            for row in data
        ]

        # Initial prediction: log odds of the positive class.
        positives = sum(actual)
        prior = (
                (positives + 0.5)
                / (len(actual) + 1.0)
        )
        self.initial_score = math.log(
            prior / (1.0 - prior)
        )
        scores = [
            self.initial_score
            for _ in data
        ]

        # Sequentially fit regression trees to residuals.
        for iteration in range(self.n_estimators):
            probabilities = [
                sigmoid(score)
                for score in scores
            ]
            residuals = [
                y - p
                for y, p in zip(actual, probabilities)
            ]

            tree = build_regression_tree(
                data=data,
                residuals=residuals,
                features=self.features,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=max(
                    10, self.min_samples_leaf * 2
                ),
                max_features=None,
                max_thresholds=16,
                seed=self.seed + iteration
            )

            tree_predictions = tree.predict(data)
            for i in range(len(scores)):
                scores[i] += (
                        self.learning_rate
                        * tree_predictions[i]
                )
            self.trees.append(tree)
            if (iteration + 1) % 10 == 0:
                print(
                    "Gradient Boosting:",
                    iteration + 1,
                    "/",
                    self.n_estimators
                )
        return self

    def predict_scores(self, data):
        scores = []
        for row in data:
            score = self.initial_score
            for tree in self.trees:
                score += (
                        self.learning_rate
                        * tree.predict_one(row)
                )
            scores.append(score)
        return scores

    def predict_probabilities(self, data):
        return [
            sigmoid(score)
            for score in self.predict_scores(data)
        ]

    def predict(self, data, threshold=THRESHOLD):
        probabilities = self.predict_probabilities(data)
        return [
            1 if probability >= threshold else 0
            for probability in probabilities
        ]


def main(test: list[dict], train: list[dict]):
    print("Starting Gradient Boosting.")
    model = GradientBoosting(
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        max_depth=TREE_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        seed=RANDOM_SEED
    )

    model.fit(train)
    actual_test = [
        int(row["at_risk_flag"]) for row in test
    ]
    predictions = model.predict(test)

    scores = model.predict_scores(test)
    probabilities = [
        sigmoid(score) for score in scores
    ]

    predictions = [
        1 if probability >= THRESHOLD else 0
        for probability in probabilities
    ]

    print("\n--- Raw score statistics ---")
    print("Minimum:", min(scores))
    print("Maximum:", max(scores))
    print("Average:", sum(scores) / len(scores))

    print("\n--- Probability statistics ---")
    print("Minimum:", min(probabilities))
    print("Maximum:", max(probabilities))
    print("Average:", sum(probabilities) / len(probabilities))

    print(
        "Positive predictions:",
        sum(1 for p in predictions if p == 1)
    )
    print(
        "Negative predictions:",
        sum(1 for p in predictions if p == 0)
    )

    score_dict = {
        i: score for i, score in enumerate(scores)
    }
    actual_dict = {
        i: actual for i, actual in enumerate(actual_test)
    }
    prediction_dict = {
        i: prediction for i, prediction in enumerate(predictions)
    }

    analyzePredictions(score_dict, actual_dict)

    evaluatePerformance(
        {i: p for i, p in enumerate(predictions)},
        {i: a for i, a in enumerate(actual_test)}
    )
    return model