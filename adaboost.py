import math
from dataclasses import dataclass
from helpers import evaluatePerformance

FOREST_SIZE = 50        # Number of stumps to be included in the forest.

@dataclass
class stump:
    v: str              # Variable to be considered.
    t: float            # Threshold for the stump's decision.
    c: int              # The class to be predicted if the value >= t.
    a: float = 0.0      # Alpha value for the stump.

def main(test: list[dict], train: list[dict]):
    # Initialize
    n0 = sum(1 for row in train if row["at_risk_flag"] == 0)
    n1 = sum(1 for row in train if row["at_risk_flag"] == 1)
    weights = [
        0.5 / n0 if row["at_risk_flag"] == 0 else 0.5 / n1
        for row in train
    ]

    #weights = [1/len(train) for _ in train]
    forest = []
    actual = [row["at_risk_flag"] for row in train]
    actualTest = [row["at_risk_flag"] for row in test]
    print("Adaboost initialized.")

    # Train
    for i in range(FOREST_SIZE):
        s, e = buildStump(train, weights)
        if e==0: s.a = 10.0
        elif e<0.5: s.a = 0.5 * math.log((1-e)/e)
        stumpPredictions = predict(train, [s])
        weights = reweight(weights, stumpPredictions, actual, s.a)
        forest.append(s)
        if e==0: break
        print("Trained stump ", i+1, "/", FOREST_SIZE)

    # Predict and evaluate
    predictions = predict(test, forest)
    scores = predictScores(test, forest)
    print("Minimum score:", min(scores))
    print("Maximum score:", max(scores))
    print("Average score:", sum(scores) / len(scores))
    print("Positive predictions:", sum(1 for s in scores if s > 0))
    print("Negative predictions:", sum(1 for s in scores if s <= 0))
    evaluatePerformance(
        {i:p for i,p in enumerate(predictions)},
        {i:a for i,a in enumerate(actualTest)}
    )
    print(str(forest))

def buildStump(d, w):
    bestStump = None
    minError = float('inf')

    for f in d[0]:
        if f == "at_risk_flag": continue
        values = sorted(set(
            row[f] for row in d if row[f] is not None
        ))

        if not values: continue
        thresholds = [
            (values[i] + values[i+1]) / 2
            for i in range(len(values) - 1)
        ]

        thresholds = [values[0] - 1] + thresholds + [values[-1] + 1]
        for threshold in thresholds:
            for c in [0, 1]:
                candidate = stump(f, threshold, c)
                predictions = predictStump(candidate, d)
                error = sum(
                    w[i]
                    for i in range(len(d))
                    if predictions[i] != d[i]["at_risk_flag"]
                )

                if error < minError:
                    minError = error
                    bestStump = candidate

    return bestStump, minError

def predict(d, f: list[stump]):
    predictions = []
    for row in d:
        score = 0.0
        for s in f:
            value = row[s.v]
            if value is None: prediction = 0.0
            elif value >= s.t: prediction = float(s.c)
            else: prediction = float(1 - s.c)

            # Convert prediction to -1 or +1 for voting.
            score += s.a * (2 * prediction - 1)
        predictions.append(1 if score > 0 else 0)
    return predictions

def reweight(ws, p, actual, a):
    newWeights = []
    for i in range(len(ws)):
        y = 2*actual[i]-1
        h = 2*p[i]-1
        w = ws[i] * math.exp(-a * y * h)
        newWeights.append(w)
    total = sum(newWeights)
    return [w/total for w in newWeights]

def predictStump(s: stump, d):
    predictions = []
    for row in d:
        v = row[s.v]
        if v is None: predictions.append(0.0)
        elif (v>=s.t): predictions.append(float(s.c))
        else: predictions.append(float(1-s.c))
    return predictions

def predictScores(d, forest):
    scores = []
    for row in d:
        score = 0.0
        for s in forest:
            value = row[s.v]
            if value is None:
                prediction = 0.0
            elif value >= s.t:
                prediction = float(s.c)
            else:
                prediction = float(1 - s.c)
            score += s.a * (2 * prediction - 1)
        scores.append(score)
    return scores