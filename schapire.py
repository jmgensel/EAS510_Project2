import random
from tree import RandomForest
from helpers import evaluatePerformance

FOREST_SIZE = 30
TREE_DEPTH = 8
MIN_SAMPLES_LEAF = 5
RANDOM_SEED = 42

def sample_with_replacement(data, count, rng):
    return [
        data[rng.randrange(len(data))]
        for _ in range(count)
    ]

# Creates a sample that C1 scores roughly 50% on, for use in training C2.
def make_balanced_correctness_sample(data, predictions, actual, rng):
    correct = []
    incorrect = []

    for row, prediction, answer in zip(data, predictions, actual):
        if prediction == answer:
            correct.append(row)
        else:
            incorrect.append(row)

    if not correct or not incorrect:
        return sample_with_replacement(data, len(data), rng)

    half = len(data) // 2
    sample = (
            sample_with_replacement(correct, half, rng)
            + sample_with_replacement(incorrect, len(data) - half, rng)
    )

    rng.shuffle(sample)
    return sample

# Find examples where C1, C2 disagree for use in training C3.
def make_disagreement_sample(data, predictions1, predictions2, rng):
    disagreement = [
        row
        for row, p1, p2 in zip(data, predictions1, predictions2)
        if p1 != p2
    ]

    # If no disagreement exists, use original training data.
    if not disagreement: return list(data)
    return disagreement

# Take a vote from trained trees in all forests.
def majority_vote(forests, data):
    all_predictions = [
        forest.predict(data)
        for forest in forests
    ]

    final_predictions = []
    for i in range(len(data)):
        votes = sum(
            predictions[i]
            for predictions in all_predictions
        )
        final_predictions.append(
            1 if votes >= 2 else 0
        )
    return final_predictions

def main(test: list[dict], train: list[dict]):
    rng = random.Random(RANDOM_SEED)
    actual_train = [
        int(row["at_risk_flag"]) for row in train
    ]
    actual_test = [
        int(row["at_risk_flag"]) for row in test
    ]

    print("Starting Schapire boosting.")

    # C1: Train on a random subset of the training data.
    subset_size = max(2, int(len(train) * 0.80))

    t1 = rng.sample(
        train,
        min(subset_size, len(train))
    )

    c1 = RandomForest(
        n_trees=FOREST_SIZE,
        max_depth=TREE_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        seed=RANDOM_SEED
    )

    c1.fit(t1)
    predictions1 = c1.predict(train)
    print("C1 trained.")

    # C2: Train using equal correct/incorrect groups.
    t2 = make_balanced_correctness_sample(
        train,
        predictions1,
        actual_train,
        rng
    )

    c2 = RandomForest(
        n_trees=FOREST_SIZE,
        max_depth=TREE_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        seed=RANDOM_SEED + 1
    )

    c2.fit(t2)
    predictions2 = c2.predict(train)
    print("C2 trained.")
    print("T2 size:", len(t2))

    # C3: Train using examples where C1 and C2 disagree.
    t3 = make_disagreement_sample(
        train,
        predictions1,
        predictions2,
        rng
    )

    c3 = RandomForest(
        n_trees=FOREST_SIZE,
        max_depth=TREE_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        seed=RANDOM_SEED + 2
    )

    c3.fit(t3)

    print("C3 trained.")
    print("T3 size:", len(t3))

    # --------------------------------------------------
    # Final prediction: majority vote of C1, C2, and C3.
    # --------------------------------------------------

    forests = [c1, c2, c3]
    predictions = majority_vote(forests, test)
    evaluatePerformance(
        {i: p for i, p in enumerate(predictions)},
        {i: a for i, a in enumerate(actual_test)}
    )

    return forests