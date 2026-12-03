import numpy as np

def compute_norm(arr: np.ndarray, norm_type: str) -> float:
    a= arr.ravel()
    # Your code here
    if norm_type == 'l1':
        return np.linalg.norm(a,1)
    if norm_type == 'l2':
        return np.linalg.norm(a,2)
    if norm_type == 'frobenius':
        return np.linalg.norm(arr,ord='fro')
    if norm_type == 'linf':
        return np.linalg.norm(a,ord=np.inf)