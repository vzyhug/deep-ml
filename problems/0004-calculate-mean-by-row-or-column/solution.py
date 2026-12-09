import torch

def calculate_matrix_mean(matrix, mode: str) -> torch.Tensor:
    tensor_matrix = torch.as_tensor(matrix, dtype=torch.float32)

    if mode == 'column':
        return torch.mean(tensor_matrix, dim=0)
    elif mode == 'row':
        return torch.mean(tensor_matrix, dim=1)
    else:
        return torch.tensor([], dtype=torch.float32)