import numpy as np

def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 numpy array
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
        - U: 2x2 orthogonal matrix
        - S: length-2 array of singular values
        - Vt: 2x2 orthogonal matrix (transpose of V)
    """
    # Step 1: Calculate A transpose multiplied by A
    B = A.T @ A

    # Extract elements of the symmetric matrix
    p = B[0, 0]
    q = B[0, 1]
    r = B[1, 1]

    # Step 2: Calculate the Jacobi rotation angle
    theta = 0.5 * np.arctan2(2 * q, p - r)

    # Step 3: Construct the rotation matrix V
    c = np.cos(theta)
    s = np.sin(theta)

    V = np.array([
        [c, -s],
        [s,  c]
    ])

    # Step 4: Diagonalize A.T @ A
    D = V.T @ B @ V

    # Extract eigenvalues and sort them in descending order
    eigenvalues = np.diag(D)
    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = np.maximum(eigenvalues[order], 0)
    V = V[:, order]

    # Step 5: Calculate singular values
    S = np.sqrt(eigenvalues)

    # Step 6: Calculate left singular vectors
    U = (A @ V) / S[np.newaxis, :]

    # Step 7: Calculate V transpose
    Vt = V.T

    return U, S, Vt