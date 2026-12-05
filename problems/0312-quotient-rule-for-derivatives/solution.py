import torch

def quotient_rule_derivative(g_coeffs: list, h_coeffs: list, x: float) -> torch.Tensor:
    x_tensor = torch.tensor(x,dtype=torch.float64,requires_grad=True)
    def poly(coeffs:list)->torch.Tensor:
        s = torch.tensor(0,dtype=torch.float64)
        for p,coef in enumerate(reversed(coeffs)):
            s= s+coef*(x_tensor**p)
        return s
    gx = poly(g_coeffs)
    hx = poly(h_coeffs)
    if hx !=0:
        fx = gx/hx
        return torch.autograd.grad(fx,x_tensor)[0]