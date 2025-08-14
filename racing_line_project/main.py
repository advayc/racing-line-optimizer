import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from generate_monaco_track import generate_monaco_centerline
from racing_line_optimizer import compute_racing_line, Vehicle

def plot_track(centerline):
    """Draw Monaco-style track (asphalt + curbs + grass)"""
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.set_facecolor("green")

    track_width = 12.0
    half_width = track_width / 2

    left_side, right_side = [], []
    for i in range(len(centerline) - 1):
        dx = centerline[i+1, 0] - centerline[i, 0]
        dy = centerline[i+1, 1] - centerline[i, 1]
        length = np.hypot(dx, dy)
        nx, ny = -dy/length, dx/length
        left_side.append([centerline[i, 0] + nx*half_width, centerline[i, 1] + ny*half_width])
        right_side.append([centerline[i, 0] - nx*half_width, centerline[i, 1] - ny*half_width])
    left_side = np.array(left_side)
    right_side = np.array(right_side)

    # Asphalt
    asphalt_x = np.concatenate([left_side[:,0], right_side[::-1,0]])
    asphalt_y = np.concatenate([left_side[:,1], right_side[::-1,1]])
    ax.fill(asphalt_x, asphalt_y, color="dimgray", zorder=1)

    # Curbs
    curb_width = 1.5
    for i in range(len(left_side)-1):
        color = "red" if i%2==0 else "white"
        ax.plot([left_side[i,0], left_side[i+1,0]], [left_side[i,1], left_side[i+1,1]], color=color, lw=curb_width)
        ax.plot([right_side[i,0], right_side[i+1,0]], [right_side[i,1], right_side[i+1,1]], color=color, lw=curb_width)

    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    return fig, ax

def animate_car(centerline, racing_line):
    fig, ax = plot_track(centerline)
    car_dot, = ax.plot([], [], 'yo', markersize=8, label="Car")

    def init():
        car_dot.set_data([], [])
        return car_dot,

    def update(frame):
        car_dot.set_data(racing_line[frame,0], racing_line[frame,1])
        return car_dot,

    ani = FuncAnimation(fig, update, frames=len(racing_line), init_func=init,
                        blit=True, interval=50, repeat=True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    # Generate Monaco centerline
    center = generate_monaco_centerline(scale=1.0)

    # Vehicle parameters
    veh = Vehicle(mu=1.3, g=9.81, vmax=80.0, ax_max=6.0, bx_max=10.0)

    # Compute racing line
    path_xy, v, kappa, lap_time = compute_racing_line(
        center,
        width_left=6.0,
        width_right=6.0,
        veh=veh,
        num_knots=500
    )

    print("Lap time:", lap_time)

    # Animate car on track
    animate_car(center, path_xy)
