import numpy as np

def quotient_rule_derivative(g_coeffs: list, h_coeffs: list, x: float) -> float:
    g = np.polyder(np.array(g_coeffs))
    h = np.polyder(np.array(h_coeffs))
    gx=np.polyval(np.array(g_coeffs),x)
    hx=np.polyval(np.array(h_coeffs),x)
    dgx=np.polyval(g,x)
    dhx=np.polyval(h,x)
    if hx**2 !=0:
        return float((dgx*hx-gx*dhx)/(hx**2))

