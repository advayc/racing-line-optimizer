import numpy as np

class Vehicle:
    def __init__(self, mu, g, vmax, ax_max, bx_max):
        self.mu = mu
        self.g = g
        self.vmax = vmax
        self.ax_max = ax_max
        self.bx_max = bx_max

def compute_racing_line(centerline, width_left, width_right, veh, num_knots=500):
    """
    Dummy racing line computation for testing.
    Returns path_xy, velocity array, curvature array, and lap_time.
    """
    path_xy = centerline.copy()  # simple placeholder
    v = np.full(centerline.shape[0], veh.vmax)
    kappa = np.zeros(centerline.shape[0])
    lap_time = 60.0  # dummy lap time in seconds
    return path_xy, v, kappa, lap_time
