def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    a, b = matrix[0]
    c, d = matrix[1]

    #  trace and determnant
    trace = a + d 
    det = a*d - b*c 
    
    # Discriminant of the characteristic polynomial
    discriminant = trace**2 - 4 * det

    # Two eigenvalues
    sqrt_disc = discriminant ** 0.5
    λ1 = (trace + sqrt_disc) / 2
    λ2 = (trace - sqrt_disc) / 2

    return [λ1, λ2]