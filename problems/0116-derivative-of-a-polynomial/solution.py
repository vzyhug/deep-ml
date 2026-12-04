import torch

def poly_term_derivative(c: float, x: float, n: float) -> torch.Tensor:
    if n==0:
        return torch.tensor(0)
    xt = torch.tensor(float(x),requires_grad=True)
    y = c* (xt**n)
    return torch.autograd.grad(y,xt)[0]
    
