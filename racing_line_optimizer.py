#!/usr/bin/env python3
# racing_line_optimizer.py
#
# minimal racing line optimizer using arc-length + lateral offset.
# objective: minimize lap time subject to track limits and smoothness.

import math
import numpy as np
from dataclasses import dataclass
from typing import Tuple
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
import time

# ----------------------------
# geometry helpers
# ----------------------------

def cumulative_arclength(xy: np.ndarray) -> Tuple[np.ndarray, float]:
    """xy: (N,2). Returns s for each point and total length."""
    diffs = np.diff(xy, axis=0, append=xy[:1])
    seg = np.linalg.norm(diffs, axis=1)
    s = np.cumsum(seg)
    s = np.insert(s[:-1], 0, 0.0)
    L = float(np.sum(seg))
    return s, L

def unwrap_angles(angles: np.ndarray) -> np.ndarray:
    out = np.unwrap(angles)
    return out

def unit_normals(xy: np.ndarray) -> np.ndarray:
    """Left-hand normals for a closed polyline."""
    diffs = np.diff(xy, axis=0, append=xy[:1])
    tang = diffs / np.linalg.norm(diffs, axis=1, keepdims=True)
    # left normal is (-ty, tx)
    n = np.stack([-tang[:,1], tang[:,0]], axis=1)
    # normalize again to be safe
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    return n

def curvature_from_spline(csx: CubicSpline, csy: CubicSpline, s: np.ndarray) -> np.ndarray:
    x_s  = csx(s)
    y_s  = csy(s)
    dx   = csx(s, 1)
    dy   = csy(s, 1)
    ddx  = csx(s, 2)
    ddy  = csy(s, 2)
    # curvature kappa = (dx*ddy - dy*ddx) / (dx^2 + dy^2)^(3/2)
    denom = np.power(dx*dx + dy*dy, 1.5) + 1e-12
    kappa = (dx*ddy - dy*ddx) / denom
    return kappa

# track model

@dataclass
class Track:
    center_xy: np.ndarray      # (N,2) closed loop, roughly uniform spacing
    width_left: np.ndarray     # (N,) lateral width to the left of center
    width_right: np.ndarray    # (N,) lateral width to the right of center
    s: np.ndarray              # arclength of center points
    L: float                   # lap length
    csx: CubicSpline           # x(s)
    csy: CubicSpline           # y(s)
    nx: CubicSpline            # unit normal x(s) (left)
    ny: CubicSpline            # unit normal y(s) (left)

def build_track(center_xy: np.ndarray,
                width_left_const: float,
                width_right_const: float) -> Track:
    # Ensure closed
    if np.linalg.norm(center_xy[0] - center_xy[-1]) > 1e-6:
        center_xy = np.vstack([center_xy, center_xy[0]])

    s, L = cumulative_arclength(center_xy)
    # Resample to uniform s for better splines
    N = max(400, len(center_xy))
    s_uniform = np.linspace(0, L, N, endpoint=False)

    csx_raw = CubicSpline(s, center_xy[:,0], bc_type="periodic")
    csy_raw = CubicSpline(s, center_xy[:,1], bc_type="periodic")

    center_uniform = np.column_stack([csx_raw(s_uniform), csy_raw(s_uniform)])
    # Ensure the resampled version is explicitly closed for periodic splines
    if np.linalg.norm(center_uniform[0] - center_uniform[-1]) > 1e-9:
        center_uniform = np.vstack([center_uniform, center_uniform[0]])

    # Recompute arc-length on the (now explicitly) closed, uniformly sampled centerline
    s, L = cumulative_arclength(center_uniform)
    csx = CubicSpline(s, center_uniform[:,0], bc_type="periodic")
    csy = CubicSpline(s, center_uniform[:,1], bc_type="periodic")

    # Build normals along s
    # Approximate tangent from derivative
    dx = csx(s, 1)
    dy = csy(s, 1)
    tan = np.stack([dx, dy], axis=1)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-12
    n = np.stack([-tan[:,1], tan[:,0]], axis=1)  # left normal

    nx = CubicSpline(s, n[:,0], bc_type="periodic")
    ny = CubicSpline(s, n[:,1], bc_type="periodic")

    width_left  = np.full_like(s, width_left_const, dtype=float)
    width_right = np.full_like(s, width_right_const, dtype=float)

    return Track(center_xy=center_uniform,
                 width_left=width_left,
                 width_right=width_right,
                 s=s,
                 L=L,
                 csx=csx,
                 csy=csy,
                 nx=nx,
                 ny=ny)

# ----------------------------
# vehicle and physics
# ----------------------------

@dataclass
class Vehicle:
    mu: float            # tire-road friction coefficient
    g: float             # gravity
    vmax: float          # straight-line speed cap, m/s
    ax_max: float        # max acceleration, m/s^2
    bx_max: float        # max braking decel (positive number), m/s^2

def speed_limit_from_curvature(kappa: np.ndarray, veh: Vehicle) -> np.ndarray:
    # lateral limit v_lat = sqrt(mu*g / |kappa|)
    v_lat = np.where(np.abs(kappa) < 1e-6, veh.vmax, np.sqrt(np.clip(veh.mu * veh.g / (np.abs(kappa) + 1e-9), 0, 1e9)))
    return np.minimum(v_lat, veh.vmax)

def forward_backward_pass(v_lim: np.ndarray, s: np.ndarray, veh: Vehicle) -> np.ndarray:
    # compute speed profile subject to v_lim and ax, bx
    N = len(s)
    ds = np.diff(s, prepend=s[0])  # first elem 0
    v = np.minimum(v_lim, veh.vmax)

    # forward pass, apply ax_max
    for i in range(1, N):
        v_possible = math.sqrt(max(v[i-1]**2 + 2 * veh.ax_max * ds[i], 0.0))
        v[i] = min(v[i], v_possible)

    # backward pass, apply bx_max
    for i in range(N-2, -1, -1):
        v_possible = math.sqrt(max(v[i+1]**2 + 2 * veh.bx_max * ds[i+1], 0.0))
        v[i] = min(v[i], v_possible)

    return v

# ----------------------------
# racing line parameterization
# ----------------------------

@dataclass
class LineParam:
    s: np.ndarray       # sample arc-length grid, 0..L
    d: np.ndarray       # lateral offsets, positive to the left
    # path coordinates derived via x(s) = cx(s) + d*nx(s), y(s) similarly

def lateral_bounds(track: Track) -> Tuple[np.ndarray, np.ndarray]:
    # offset d must satisfy -width_right <= d <= width_left
    lo = -track.width_right
    hi = +track.width_left
    return lo, hi

def path_from_offsets(track: Track, s: np.ndarray, d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cx = track.csx(s)
    cy = track.csy(s)
    nx = track.nx(s)
    ny = track.ny(s)
    x = cx + d * nx
    y = cy + d * ny
    return x, y

def curvature_of_path(track: Track, s: np.ndarray, d: np.ndarray) -> np.ndarray:
    # approximate by differentiating x(s) and y(s) built from splines of d(s)
    # For periodic boundary conditions SciPy requires first and last y identical.
    # Our optimization variables d are defined on [0, L) (no duplicate end point), so
    # we create an extended grid with an extra knot at L whose value equals d[0].
    if len(s) < 3:
        raise ValueError("Need at least 3 points for curvature computation")
    ds_uniform = s[1] - s[0]
    s_end = s[-1] + ds_uniform  # should equal track.L within tolerance
    # Build extended arrays
    s_ext = np.append(s, s_end)
    d_ext = np.append(d, d[0])
    d_spline = CubicSpline(s_ext, d_ext, bc_type="periodic")
    # x(s) = cx + d*nx, y(s) = cy + d*ny
    def comp_spline(cs_component, n_component, dn_component):
        # for component z = c + d*n
        z  = lambda u: cs_component(u) + d_spline(u) * n_component(u)
        dz = lambda u: cs_component(u,1) + d_spline(u,1) * n_component(u) + d_spline(u)*dn_component(u)
        ddz= lambda u: cs_component(u,2) + d_spline(u,2) * n_component(u) + 2*d_spline(u,1)*dn_component(u) + d_spline(u)*cs_component(u,3)
        return z, dz, ddz

    # dn/ds = derivative of normal. For a unit-speed frame, dn/ds = -kappa_tan * t,
    # but our c(s) not unit-speed. Use spline derivatives from nx, ny directly.
    nx_s1 = lambda u: track.nx(u, 1)
    ny_s1 = lambda u: track.ny(u, 1)

    zx, dzx, ddzx = comp_spline(track.csx, track.nx, nx_s1)
    zy, dzy, ddzy = comp_spline(track.csy, track.ny, ny_s1)

    x1 = dzx(s)
    y1 = dzy(s)
    x2 = ddzx(s)
    y2 = ddzy(s)

    denom = np.power(x1*x1 + y1*y1, 1.5) + 1e-12
    kappa = (x1*y2 - y1*x2) / denom
    return kappa

def lap_time(track: Track, veh: Vehicle, s: np.ndarray, d: np.ndarray) -> float:
    k = curvature_of_path(track, s, d)
    v_lim = speed_limit_from_curvature(k, veh)
    v = forward_backward_pass(v_lim, s, veh)
    # integrate dt = ds / v
    ds = np.diff(s, append=s[0] + track.L / len(s))
    # fix wrap ds for last segment to keep total length
    ds[-1] = track.L - np.sum(ds[:-1])
    t = np.sum(ds / np.maximum(v, 1e-6))
    return float(t)

# ----------------------------
# optimization
# ----------------------------

@dataclass
class OptSettings:
    smooth_w: float     # weight for smoothing d(s)
    slack_w: float      # penalty for bound violations
    max_iter: int

def objective_with_penalties(d_var: np.ndarray, track: Track, veh: Vehicle, s_grid: np.ndarray, settings: OptSettings) -> float:
    # periodic signal, append implicit wrap for smoothing
    d = d_var
    # smoothness penalty ~ ||d''||^2 + small ||d'||^2
    # use finite differences on uniform grid
    N = len(d)
    # assume uniform spacing
    d1 = np.roll(d, -1) - d
    d2 = np.roll(d, -1) - 2*d + np.roll(d, 1)
    smooth = np.mean(d2*d2) + 0.1*np.mean(d1*d1)

    # track limit soft penalty
    lo, hi = lateral_bounds(track)
    # interpolate bounds to this grid s_grid via periodic splines
    lo_s = CubicSpline(track.s, lo, bc_type="periodic")(s_grid)
    hi_s = CubicSpline(track.s, hi, bc_type="periodic")(s_grid)
    under = np.clip(lo_s - d, 0, np.inf)
    over  = np.clip(d - hi_s, 0, np.inf)
    slack = np.mean(under*under + over*over)

    # lap time
    t = lap_time(track, veh, s_grid, d)

    return t + settings.smooth_w*smooth + settings.slack_w*slack

def optimize_line(track: Track,
                  veh: Vehicle,
                  num_knots: int = 400,
                  settings: OptSettings = OptSettings(2e-2, 50.0, 300),
                  visualize: bool = False,
                  visualize_every: int = 1) -> LineParam:
    """Optimize racing line.
    visualize: if True, show live update of the line each optimizer iteration.
    visualize_every: update plot every N callback invocations.
    """
    s_grid = np.linspace(0, track.L, num_knots, endpoint=False)
    d0 = np.zeros_like(s_grid)

    lo, hi = lateral_bounds(track)
    lo_s = CubicSpline(track.s, lo, bc_type="periodic")(s_grid)
    hi_s = CubicSpline(track.s, hi, bc_type="periodic")(s_grid)
    margin = 0.05
    bounds = [(lo_s[i] + margin, hi_s[i] - margin) for i in range(num_knots)]

    cb = None
    if visualize:
        try:
            import matplotlib.pyplot as plt
            plt.ion()
            fig, ax = plt.subplots(figsize=(6,6))
            ax.set_title("Racing Line Optimization (live)")
            # Draw centerline and bounds (coarse)
            ax.plot(track.center_xy[:,0], track.center_xy[:,1], color='gray', lw=0.8, label='Center')
            s_coarse = np.linspace(0, track.L, 120, endpoint=False)
            cx = track.csx(s_coarse); cy = track.csy(s_coarse)
            nx = track.nx(s_coarse); ny = track.ny(s_coarse)
            lpx = cx + track.width_left[:len(s_coarse)]*nx
            lpy = cy + track.width_left[:len(s_coarse)]*ny
            rpx = cx - track.width_right[:len(s_coarse)]*nx
            rpy = cy - track.width_right[:len(s_coarse)]*ny
            ax.plot(lpx, lpy, '--', color='lightblue', lw=0.6)
            ax.plot(rpx, rpy, '--', color='lightblue', lw=0.6)
            ax.axis('equal')
            best_line, = ax.plot([], [], color='red', lw=1.8, label='Current line')
            text_handle = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top', ha='left', fontsize=8)
            ax.legend(loc='lower left', fontsize=8)
            fig.canvas.draw(); fig.canvas.flush_events()

            iter_counter = {'k':0, 'best_f': float('inf'), 'last_t': time.time()}

            def update_plot(d_cur):
                x, y = path_from_offsets(track, s_grid, d_cur)
                best_line.set_data(x, y)
                fval = objective_with_penalties(d_cur, track, veh, s_grid, settings)
                if fval < iter_counter['best_f']:
                    iter_counter['best_f'] = fval
                text_handle.set_text(f"iter {iter_counter['k']}\nobj {fval:.3f}\nbest {iter_counter['best_f']:.3f}")
                fig.canvas.draw_idle()
                plt.pause(0.001)

            def callback(xk):
                iter_counter['k'] += 1
                if iter_counter['k'] % visualize_every == 0:
                    update_plot(xk)
            cb = callback
        except Exception as e:
            print("Visualization disabled:", e)
            cb = None

    res = minimize(
        fun=lambda d: objective_with_penalties(d, track, veh, s_grid, settings),
        x0=d0,
        method="L-BFGS-B",
        bounds=bounds,
        callback=cb,
        options=dict(maxiter=settings.max_iter, ftol=1e-8)
    )

    if visualize and cb is not None:
        # Final update
        try:
            update_plot = locals().get('update_plot')
            if update_plot:
                update_plot(res.x)
        except Exception:
            pass

    return LineParam(s=s_grid, d=res.x)

# ----------------------------
# example track generator
# ----------------------------

def build_example_track() -> Track:
    # build a simple asymmetric course
    # parametric base loop
    M = 300
    t = np.linspace(0, 2*np.pi, M, endpoint=False)
    # kidney shape
    r = 50 + 10*np.sin(2*t) + 5*np.sin(5*t)
    x = r * np.cos(t)
    y = 0.8*r * np.sin(t) + 10*np.sin(3*t)
    center = np.column_stack([x, y])

    track = build_track(center, width_left_const=6.0, width_right_const=6.0)
    return track

# ----------------------------
# public api
# ----------------------------

def compute_racing_line(centerline_xy: np.ndarray,
                        width_left: float,
                        width_right: float,
                        veh: Vehicle,
                        num_knots: int = 400) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Inputs:
      centerline_xy: Nx2 closed loop.
      width_left, width_right: meters.
      veh: vehicle params.
    Returns:
      path_xy: Nx2 optimal racing line coordinates
      speed_profile: N array of m/s along path samples
      curvature: N array curvature along path
      lap_time_s: scalar seconds
    """
    track = build_track(centerline_xy, width_left, width_right)
    settings = OptSettings(smooth_w=2e-2, slack_w=50.0, max_iter=400)
    line = optimize_line(track, veh, num_knots=num_knots, settings=settings)

    # Build final path, curvature, speed, lap time
    x, y = path_from_offsets(track, line.s, line.d)
    kappa = curvature_of_path(track, line.s, line.d)
    v_lim = speed_limit_from_curvature(kappa, veh)
    v = forward_backward_pass(v_lim, line.s, veh)
    T = np.sum(np.diff(line.s, append=line.s[0] + track.L/len(line.s)).astype(float) / np.maximum(v, 1e-6))
    path_xy = np.column_stack([x, y])
    return path_xy, v, kappa, float(T)

# ----------------------------
# Script entry with demo
# ----------------------------

if __name__ == "__main__":
    # Vehicle setup
    veh = Vehicle(
        mu=1.3,         # sticky tires
        g=9.81,
        vmax=80.0,      # m/s, ~288 km/h
        ax_max=6.0,     # strong acceleration
        bx_max=10.0     # strong braking
    )
    # Example track
    track = build_example_track()

    # Optimize
    line = optimize_line(track, veh, num_knots=500, settings=OptSettings(2e-2, 50.0, 600), visualize=True, visualize_every=1)

    # Outputs
    x, y = path_from_offsets(track, line.s, line.d)
    kappa = curvature_of_path(track, line.s, line.d)
    v_lim = speed_limit_from_curvature(kappa, veh)
    v = forward_backward_pass(v_lim, line.s, veh)
    ds = np.diff(line.s, append=line.s[0] + track.L/len(line.s))
    ds[-1] = track.L - np.sum(ds[:-1])
    lap_time_s = float(np.sum(ds / np.maximum(v, 1e-6)))

    # Print quick stats
    print(f"Track length: {track.L:.1f} m")
    print(f"Lap time: {lap_time_s:.2f} s")
    print(f"Mean speed: {track.L / lap_time_s:.2f} m/s")

    # Optional plotting if matplotlib available
    try:
        import matplotlib.pyplot as plt
        fig1 = plt.figure()
        plt.plot(track.center_xy[:,0], track.center_xy[:,1], label="Centerline")
        plt.plot(x, y, label="Racing line")
        # Draw simple bounds at coarse samples
        s_coarse = np.linspace(0, track.L, 80, endpoint=False)
        cx = track.csx(s_coarse)
        cy = track.csy(s_coarse)
        nx = track.nx(s_coarse)
        ny = track.ny(s_coarse)
        lpx = cx + track.width_left[:len(s_coarse)]*nx
        lpy = cy + track.width_left[:len(s_coarse)]*ny
        rpx = cx - track.width_right[:len(s_coarse)]*nx
        rpy = cy - track.width_right[:len(s_coarse)]*ny
        plt.plot(lpx, lpy, linestyle="--", linewidth=0.8)
        plt.plot(rpx, rpy, linestyle="--", linewidth=0.8)
        plt.axis("equal")
        plt.legend()
        plt.title("Track and racing line")

        fig2 = plt.figure()
        s_km = line.s / 1000.0
        plt.plot(s_km, v * 3.6)
        plt.xlabel("s [km]")
        plt.ylabel("speed [km/h]")
        plt.title("Speed profile")

        plt.show()
    except Exception as e:
        print("Plotting skipped:", e)
