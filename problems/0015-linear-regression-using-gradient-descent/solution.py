import torch

def linear_regression_gradient_descent(X, y, alpha, iterations) -> torch.Tensor:
    """
    Perform linear regression using gradient descent with PyTorch autograd.

    Args:
        X: Feature matrix (m, n) - can be tensor or array-like
        y: Target vector (m,) - can be tensor or array-like  
        alpha: Learning rate
        iterations: Number of gradient descent iterations
    
    Returns:
        Learned weights as a 1D tensor of shape (n,)
    """
    m,n = X.shape
    weights = torch.zeros(n,dtype=X.dtype,device=X.device)
    for _ in range(iterations):
        predictions = X @ weights
        errors = predictions -y 
        gradient = (1/m) * X.T @ errors
        weights -= alpha * gradient
    return weights
