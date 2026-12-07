import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    m,n = X.shape
    weights = np.zeros(n)
    for _ in range(iterations):
        predictions = X.dot(weights)
        errors = predictions - y
        gradient = (1/m) * X.T.dot(errors)
        weights -= alpha*gradient
    return weights
