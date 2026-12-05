import math

def gaussian(value, mean, sd):
    try:
        if sd <= 0:
            sd = 1e-6

        return (
                -math.log(sd * math.sqrt(2 * math.pi))
                - ((value - mean) ** 2) / (2 * (sd ** 2))
        )
    except (ValueError, OverflowError, TypeError):
        return float('-inf')

def evaluatePerformance(p, a):
    TP, TN, FP, FN = 0, 0, 0, 0
    for k, v in p.items():
        if v == a[k]:
            if v == 1.0: TP += 1
            else: TN += 1
        else:
            if v == 1.0: FP += 1
            else: FN += 1
    acc = (TP+TN) / (TP+TN+FP+FN)
    if (TP+FP>0): pre = TP / (TP+FP)
    else: pre = 0
    if (TP+FN>0): rec = TP / (TP+FN)
    else: rec = 0

    # print(str(numCorrect) + " predictions were accurate, and " + str(numIncorrect) + " were incorrect.")
    print("Accuracy: " + str(acc) + "; Precision: " + str(pre) + "; Recall: " + str(rec))
    print(f"TP: {TP}, TN: {TN}, FP: {FP}, FN: {FN}")