import numpy as np

def make_diagonal(x):
    # Your code here
    return np.diag(x)


def make_diagonal(x):
    n = len(x)

    result = np.zeros((n, n))

    for i in range(n):
        result[i, i] = x[i]

    return result