import numpy as np
def solve_jacobi(A: np.ndarray, b: np.ndarray, n: int) -> list:
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    # Extract diagonal elements
    diagonal = np.diag(A)

    if np.any(diagonal == 0):
        return None
    
    # Remove diagonal elments
    R = A - np.diag(diagonal)

    # Initialize solution with zeros:
    x = np.zeros(len(b))

    # perform n iterations of calculations
    for _ in range(n):
         x = (b - R @ x) / diagonal

    return np.round(x, 4).tolist()