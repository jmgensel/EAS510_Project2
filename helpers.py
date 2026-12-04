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

