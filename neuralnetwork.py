# AI DISCLOSURE: Some code here may be AI-assisted. This is reworked code from another class.

from cmath import isfinite
from adaboost import predict
from helpers import tanh as tanh, evaluatePerformance
import numpy as np
import matplotlib.pyplot as plt

# Hyperparameters
HIDDEN_NEURONS  = 16            # Number of hidden neurons
LEARNING_RATE   = 0.0005         # Initial learning rate
ADJUST_ETA      = 0.90          # Amount learning rate is adjusted by if MSE increases between epochs
CONVERGENCE_AT  = 0.00001       # Minimal decrease between epochs before patience is spent
PATIENCE        = 10            # Number of consecutive epochs with MSE decrease less than CONVERGENCE_AT before training terminates
MAX_EPOCHS      = 2500          # Absolute maximum number of epochs allowed
INIT_W_MULT     = 1             # Value that the initial weights are multiplied by
RUNS            = 1             # Minimum number of times the model should be trained; more runs will occur if no usable run has occurred by this number
THRESHOLD       = 0.5
TARGET          = "at_risk_flag"

# Defines and initializes the neural network
def buildNetwork(inputNeurons):
    return (
        np.random.randn(inputNeurons, HIDDEN_NEURONS)
        * np.sqrt(1.0 / inputNeurons),

        np.random.randn(HIDDEN_NEURONS)
        * np.sqrt(1.0 / HIDDEN_NEURONS)
    )

# Trains the network
def trainNetwork(train, w1, w2):
    mse_history = []        # Uses weighted MSE
    eta = LEARNING_RATE
    patience_spent = 0

    features = [
        key for key in train[0]
        if key != TARGET
    ]

    # Convert dictionaries into a feature matrix and target array
    x = np.array([
        [
            0.0 if row[f] is None else float(row[f])
            for f in features
        ]
        for row in train
    ])

    d = np.array([
        float(row[TARGET])
        for row in train
    ])
    positive_count = np.sum(d == 1)
    negative_count = np.sum(d == 0)
    positive_weight = len(d) / (2.0 * positive_count)
    negative_weight = len(d) / (2.0 * negative_count)

    # Initialize biases
    b1 = np.zeros(HIDDEN_NEURONS)
    b2 = 0.0

    for epoch in range(MAX_EPOCHS):

        # Save weights in case this epoch worsens error
        saved_w1 = w1.copy()
        saved_w2 = w2.copy()
        saved_b1 = b1.copy()
        saved_b2 = b2

        # Randomize training order
        examples = np.random.permutation(len(x))

        for i in examples:

            # Forwards
            hidden_input = np.dot(x[i], w1) + b1
            hidden_output = np.tanh(hidden_input)
            output = np.dot(w2, hidden_output) + b2
            class_weight = (
                positive_weight if d[i] == 1
                else negative_weight
            )
            output_error = class_weight * (d[i] - output)
            hidden_error = (
                    output_error
                    * w2
                    * (1 - hidden_output**2)
            )

            # Backwards
            w2 += eta * output_error * hidden_output
            b2 += eta * output_error
            w1 += eta * np.outer(x[i], hidden_error)
            b1 += eta * hidden_error

        # Predictions and MSE
        predictions = []

        for xi in x:
            hidden = np.tanh(np.dot(xi, w1) + b1)
            predictions.append(np.dot(w2, hidden) + b2)

        predictionsNP = np.array(predictions)

        weights = np.where(
            d == 1,
            positive_weight,
            negative_weight
        )

        mse = np.mean(weights * (d - predictionsNP)**2)
        mse_history.append(mse)

        # Catch NAN and terminate run
        if not isfinite(mse):
            break

        # Update learning rate / check convergence
        if len(mse_history) >= 3:

            if mse_history[-1] > mse_history[-2]:

                eta *= ADJUST_ETA
                patience_spent = 0

                # Restore previous weights
                w1 = saved_w1.copy()
                w2 = saved_w2.copy()
                b1 = saved_b1.copy()
                b2 = saved_b2

            elif abs(mse_history[-1] - mse_history[-2]) < CONVERGENCE_AT:
                patience_spent += 1

            else:
                patience_spent = 0

        if patience_spent >= PATIENCE:
            break

        if epoch>0 and epoch%100 == 0:
            print("Completed epoch " + str(epoch) + "/" + str(MAX_EPOCHS) + "; WMSE: " + str(mse))

    return w1, w2, b1, b2, mse_history, features

def predictNN(data, features, w1, w2, b1, b2):
    predictions = []
    for row in data:
        x = np.array([
            0.0 if row.get(f) is None else float(row[f])
            for f in features
        ])
        hidden_input = np.dot(x, w1) + b1
        hidden_output = np.tanh(hidden_input)
        output = np.dot(w2, hidden_output) + b2
        predictions.append(output)

    return predictions

def main(test, train):
    print("Starting Neural Network.")
    best_mse = float('inf')
    best_network = None
    run = 0

    features = [
        key for key in train[0]
        if key != TARGET
    ]

    # Perform a minimum of 10 runs, while ensuring at least one did not return inf/nan
    while run<RUNS or not isfinite(best_mse):
        w1, w2 = buildNetwork(len(features))
        w1, w2, b1, b2, mse_history, _ = trainNetwork(train, w1, w2)
        final_mse = mse_history[-1]
        print(f"Run {run+1}: WMSE = {final_mse:.6f}")

        # Save best-performing network
        if final_mse < best_mse:
            best_mse = final_mse
            best_network = (
                w1.copy(),
                w2.copy(),
                b1.copy(),
                b2
            )
        run += 1

    # Retrieve and use best network
    w1, w2, b1, b2 = best_network
    outputs = predictNN(test, features, w1, w2, b1, b2)
    predictions = [
        1 if output >= THRESHOLD else 0
        for output in outputs
    ]
    actual = [
        int(row[TARGET])
        for row in test
    ]
    evaluatePerformance(
        {i: p for i, p in enumerate(predictions)},
        {i: a for i, a in enumerate(actual)}
    )