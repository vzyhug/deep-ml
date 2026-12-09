import torch

def descriptive_statistics(data) -> dict:
    if not isinstance(data, torch.Tensor):
        data = torch.tensor(data, dtype=torch.float64)
    else:
        data = data.to(torch.float64)

    mean = torch.mean(data)
    
    # Dùng quantile(0.50) thay vì torch.median() để lấy trung bình 2 số giữa khi N chẵn
    median = torch.quantile(data, 0.50)
    
    vals, counts = torch.unique(data, return_counts=True)
    mode_val = vals[torch.argmax(counts)].item()
    # Nếu mode là số nguyên (ví dụ 4.0) thì chuyển về int (4) để khớp test case
    mode = int(mode_val) if mode_val.is_integer() else mode_val

    variance = torch.var(data, correction=0)
    std_dev = torch.std(data, correction=0)
    percentiles = {
        '25th': torch.quantile(data, 0.25),
        '50th': median,
        '75th': torch.quantile(data, 0.75)
    }
    iqr = percentiles['75th'] - percentiles['25th']

    return {
        'mean': mean.item(),
        'median': median.item(),
        'mode': mode,
        'variance': variance.item(),
        'standard_deviation': std_dev.item(),
        '25th_percentile': percentiles['25th'].item(),
        '50th_percentile': percentiles['50th'].item(),
        '75th_percentile': percentiles['75th'].item(),
        'interquartile_range': iqr.item()
    }