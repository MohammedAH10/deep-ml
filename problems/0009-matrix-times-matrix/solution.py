import numpy as np
def matrixmul(U:list[list[int|float]], V:list[list[int|float]])-> list[list[int|float]]:
    U = np.array(U)
    V = np.array(V)

    if U.ndim != 2 or V.ndim != 2:
        return -1

    if U.shape[1] != V.shape[0]:
        return -1

    num_rows = U.shape[0]
    num_cols = V.shape[1]

    result = np.zeros((num_rows, num_cols))

    for i in range(num_cols):
        vi = V[:, i]
        Uvi = U @ vi
        result[:, i] = Uvi

    return result.tolist()