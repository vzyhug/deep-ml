import numpy as np

def gradient_direction_magnitude(gradient: list) -> dict:
    grad_arr = np.array(gradient)
    magnitude = np.linalg.norm(grad_arr)
    if magnitude==0:
        direction=np.zeros_like(grad_arr)
        descent_direction=np.zeros_like(grad_arr)
    else:
        direction =grad_arr/magnitude
        descent_direction = -direction
    return {
        'magnitude':magnitude,
        'direction':direction.tolist(),
        'descent_direction':descent_direction.tolist()
    }