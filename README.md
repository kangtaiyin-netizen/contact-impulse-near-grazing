# Controlling contact impulse near grazing in adaptive Runge–Kutta integration

Companion code and numerical tests for the paper *Controlling contact impulse near grazing in adaptive Runge–Kutta integration*.

## Contents

- `Controlling contact impulse near grazing in adaptive Runge–Kutta integration.py` — generates all initial conditions, rational tests, reference solutions, simulation records, table summaries and figures.

## Requirements

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
```

## Usage

Run from the directory containing the script:

```bash
python "Controlling contact impulse near grazing in adaptive Runge–Kutta integration.py" --quick --out smoke
python "Controlling contact impulse near grazing in adaptive Runge–Kutta integration.py" --out results --workers 5
```

The `--quick` option uses smaller grids for installation checks. The full run produces the tables, figures, pass histories, final estimates and timing repetitions reported in the paper; `manifest.json` records the software versions and pass counts.

No input data files or network requests are required. The program requires the RK45 continuous-extension coefficients exposed by the tested SciPy release.