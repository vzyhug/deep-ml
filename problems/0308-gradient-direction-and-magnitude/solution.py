import torch

def gradient_direction_magnitude(gradient: list) -> dict:
    grad_ts = torch.tensor(gradient,dtype=torch.float64)
    magnitude = torch.norm(grad_ts)
    if magnitude==0:
        direc=torch.zeros_like(grad_ts)
        des_direc = torch.zeros_like(grad_ts)
    else:
        direc= grad_ts/magnitude
        des_direc=-direc
    return{
        'magnitude':magnitude,
        'direction': direc,
        'descent_direction': des_direc
    }