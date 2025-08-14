import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_monaco_centerline(n=1000, scale=1.0):
    """
    Generate a more realistic Circuit de Monaco layout centerline.
    """
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    
    # Create base radii for straights and corners
    r = (
        100                                # base radius
        + 20*np.sin(1*angles)              # gentle wavy
        - 35*np.exp(-((angles - 0.5)**2) / 0.02)   # tight corner 1
        - 25*np.exp(-((angles - 1.5)**2) / 0.015)  # tight corner 2
        + 15*np.exp(-((angles - 2.5)**2) / 0.03)   # chicane
        - 30*np.exp(-((angles - 3.5)**2) / 0.02)   # hairpin
        + 10*np.sin(3*angles)             # small curves
    )
    
    x = r * np.cos(angles)
    y = r * np.sin(angles)
    
    return np.column_stack([x * scale, y * scale])

def plot_track(track):
    plt.figure(figsize=(10, 10))
    plt.plot(track[:,0], track[:,1], '-k')
    plt.scatter(track[::50,0], track[::50,1], c='red', s=15)
    plt.title("Synthetic Monaco-style Track Centerline")
    plt.axis('equal')
    plt.show()

def save_csv(track, filename="monaco_track.csv"):
    df = pd.DataFrame(track, columns=['x', 'y'])
    df.to_csv(filename, index=False)
    print(f"Saved track as {filename}")

if __name__ == "__main__":
    track = generate_monaco_centerline(scale=1.0)
    plot_track(track)
    save_csv(track)
