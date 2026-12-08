import math
from dataclasses import dataclass
from helpers import evaluatePerformance, analyzePredictions

FOREST_SIZE = 115       # Number of stumps to be included in the forest.

@dataclass
class stump:
    v: str              # Variable to be considered.
    t: float            # Threshold for the stump's decision.
    c: int              # The class to be predicted if the value >= t.
    a: float = 0.0      # Alpha value for the stump.

def main(test: list[dict], train: list[dict]):
    print("Starting Adaboost.")
    # Initialize
    n0 = sum(1 for row in train if row["at_risk_flag"] == 0)
    n1 = sum(1 for row in train if row["at_risk_flag"] == 1)

    weights = [
        0.5 / n0 if row["at_risk_flag"] == 0 else .5 / n1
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
    analyzePredictions(
        {i: s for i, s in enumerate(scores)},
        {i: a for i, a in enumerate(actualTest)}
    )
    evaluatePerformance(
        {i:p for i,p in enumerate(predictions)},
        {i:a for i,a in enumerate(actualTest)}
    )

# AI Disclosure: I had AI rewrite this function from my very slow initial implementation.
def buildStump(d, w):
    bestStump = None
    minError = float('inf')

    # Iterate through every feature.
    for f in d[0]:
        if f == "at_risk_flag": continue

        # Sort non-missing examples by feature value.
        sortedData = []
        missingError = 0.0
        total0 = 0.0
        total1 = 0.0

        for i, row in enumerate(d):
            value = row[f]
            label = row["at_risk_flag"]
            if value is None:
                if label == 1:
                    missingError += w[i]
                continue

            value = float(value)
            sortedData.append((value, label, w[i]))
            if label == 0: total0 += w[i]
            else: total1 += w[i]

        if not sortedData:
            continue

        sortedData.sort(key=lambda x: x[0])
        left0 = 0.0
        left1 = 0.0

        def checkThreshold(threshold):
            nonlocal bestStump, minError
            right0 = total0 - left0
            right1 = total1 - left1
            error0 = missingError + left0 + right1
            error1 = missingError + left1 + right0

            if error0 < minError:
                minError = error0
                bestStump = stump(f, threshold, 0)
            if error1 < minError:
                minError = error1
                bestStump = stump(f, threshold, 1)

        # Evaluate the threshold before the first distinct value.
        checkThreshold(sortedData[0][0])
        i = 0
        n = len(sortedData)

        while i < n:
            value = sortedData[i][0]
            while i < n and sortedData[i][0] == value:
                _, label, weight = sortedData[i]

                if label == 0:
                    left0 += weight
                else:
                    left1 += weight

                i += 1

            # Determine the next possible threshold.
            if i < n:
                threshold = sortedData[i][0]
            else:
                threshold = math.nextafter(value, math.inf)
            checkThreshold(threshold)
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