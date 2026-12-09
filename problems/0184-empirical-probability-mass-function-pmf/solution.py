import torch

def empirical_pmf(samples: torch.Tensor) -> list:
    if not torch.is_tensor(samples):
        samples = torch.tensor(list(samples), dtype=torch.long)

    total_samples = samples.numel()
    if total_samples == 0:
        return []

    # torch.unique mặc định tự động sắp xếp giá trị tăng dần (sorted=True)
    values, counts = torch.unique(samples, return_counts=True)
    probs = counts.float() / total_samples

    # Trả về list các tuple (int, float) giống hệt phiên bản Python thuần
    return list(zip(values.tolist(), probs.tolist()))