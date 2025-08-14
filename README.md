# Racing Line Optimizer

A Python-based racing line optimization system that generates optimal racing lines for race tracks using mathematical optimization techniques. This project currently features a Monaco Grand Prix circuit simulation with visualization capabilities.

## Features

- **Track Generation**: Procedural generation of racing track layouts (Monaco GP style)
- **Racing Line Optimization**: Computational optimization for finding the fastest racing line
- **Visualization**: Real-time animated visualization of cars following the racing line
- **Vehicle Physics**: Configurable vehicle parameters including grip, acceleration, and braking limits

## Project Structure

```
racing_line_optimizer/
├── racing_line_project/
│   ├── main.py                    # Main execution and visualization
│   ├── racing_line_optimizer.py   # Core optimization algorithms
│   ├── generate_monaco_track.py   # Track generation utilities
│   └── monaco_track.csv          # Generated track data
├── racing_line_optimizer.py       # Alternative implementation
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/advayc/pygame.git
cd pygame
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the main simulation:
```bash
cd racing_line_project
python main.py
```

This will:
- Generate a Monaco-style race track
- Compute the optimal racing line
- Display an animated visualization of a car following the racing line

### Vehicle Configuration

You can customize vehicle parameters in the code:

```python
from racing_line_optimizer import Vehicle

# Create a vehicle with custom parameters
vehicle = Vehicle(
    mu=1.2,        # Friction coefficient
    g=9.81,        # Gravitational acceleration
    vmax=80.0,     # Maximum velocity (m/s)
    ax_max=8.0,    # Maximum acceleration (m/s²)
    bx_max=12.0    # Maximum braking force (m/s²)
)
```

## Technical Details

### Track Generation

The Monaco track generator (`generate_monaco_track.py`) creates a realistic circuit layout using:
- Parametric curves for smooth track sections
- Variable radius turns mimicking real Monaco GP corners
- Configurable track width and safety margins

### Racing Line Optimization

The optimization algorithm considers:
- Vehicle dynamics and physics constraints
- Track boundaries and safety margins
- Curvature-based speed limits
- Optimal trajectory planning

### Visualization

The visualization system features:
- Track rendering with asphalt, curbs, and grass
- Real-time car animation following the racing line
- Customizable track appearance and styling

## Dependencies

- `numpy` - Numerical computations
- `matplotlib` - Visualization and animation
- `pandas` - Data handling and CSV operations

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Future Enhancements

- [ ] Real track data import (F1 circuits)
- [ ] Multi-objective optimization (speed vs. safety)
- [ ] 3D track visualization
- [ ] Tire degradation modeling
- [ ] Weather condition simulation
- [ ] Multiplayer racing simulation

## License

This project is open source and available under the [MIT License](LICENSE).

## Acknowledgments

- Inspired by real Formula 1 racing line optimization techniques
- Monaco Grand Prix circuit layout reference
- Racing physics and vehicle dynamics literature
