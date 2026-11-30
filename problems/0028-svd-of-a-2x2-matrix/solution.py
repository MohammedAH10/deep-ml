import numpy as np

def svd_2x2(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix.

    Returns:
        U: 2x2 orthogonal matrix
        s: 1D array of singular values
        V: 2x2 orthogonal matrix (V transpose)
    """

    # Step 1: Calculate A transpose multiplied by A
    B = A.T @ A

    # Step 2: Extract elements of the symmetric matrix
    a = B[0, 0]
    b = B[0, 1]
    d = B[1, 1]

    # Step 3: Calculate the Jacobi rotation angle
    theta = 0.5 * np.arctan2(2 * b, a - d)

    # Step 4: Construct the right singular vector matrix
    c = np.cos(theta)
    sn = np.sin(theta)

    R = np.array([
        [c, -sn],
        [sn,  c]
    ])

    # Step 5: Calculate eigenvalues
    D = R.T @ B @ R

    eigenvalues = np.diag(D)

    # Sort eigenvalues in descending order
    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = np.maximum(eigenvalues[order], 0)
    R = R[:, order]

    # Step 6: Calculate singular values
    s = np.sqrt(eigenvalues)

    # Step 7: Calculate U
    U = np.zeros((2, 2))

    tolerance = np.finfo(float).eps * s[0] * 10

    if s[0] > tolerance:
        U[:, 0] = (A @ R[:, 0]) / s[0]

        if s[1] > tolerance:
            U[:, 1] = (A @ R[:, 1]) / s[1]
        else:
            # Complete U with an orthogonal vector
            U[:, 1] = [-U[1, 0], U[0, 0]]
    else:
        # Handles the zero matrix
        U = np.eye(2)

    # Step 8: V is the transpose of R
    V = R.T

    return U, s, V