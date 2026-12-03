import torch

def compute_norm(arr: torch.Tensor, norm_type: str) -> float:
    a= arr.float().ravel()
    # Your code here
    if norm_type == 'l1':
        return torch.linalg.norm(a,1).item()
    if norm_type == 'l2':
        return torch.linalg.norm(a,2).item() 
    if norm_type == 'frobenius':
        if arr.ndim != 2:
            raise ValueError("Frobenius norm requires a 2D matrix.")
        return torch.linalg.norm(arr, ord='fro').item()
    if norm_type == 'linf':
        return torch.linalg.norm(a,ord=torch.inf).item()