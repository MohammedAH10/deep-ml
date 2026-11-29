def determinant_4x4(matrix: list[list[int|float]]) -> float:
    # Your recursive implementation here
    if len(matrix) == 2:
        return (
            matrix[0][0] * matrix[1][1]
            -  matrix[0][1] * matrix[1][0]
        )
    det = 0
    for j in range(len(matrix)):
        minor = [
            [matrix[i][k] for k in range(len(matrix)) if k != j] 
            for i in range(1, len(matrix))
        ]
        sign = (-1) ** j

        det += sign * matrix[0][j] * determinant_4x4(minor)

    return det 