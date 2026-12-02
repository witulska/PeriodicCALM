# periodic_CALM

`periodic_CALM` is a lightweight anomaly detector for periodic signals. The
algorithm learns a phase-synchronous template and a cyclic envelope from
training data, then combines two alarm signals:

1. CALM deviation from the template,
2. observations outside the cyclic envelope.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Quick example

```python
import numpy as np

from periodic_CALM import AnomalyDetector

train = np.sin(np.arange(1200) * 2 * np.pi / 12)
test = np.sin(np.arange(600) * 2 * np.pi / 12)
test[120] += 5

detector = AnomalyDetector(cycle_length=12)
result = detector.fit_predict(train, test)

# Default: one decision for each observation.
observation_flags = result.anomaly

# Optional: decisions for complete cycles.
cycle_result = detector.predict(test, decision_level="cycle")
cycle_flags = cycle_result.anomaly
```

Incomplete trailing cycles are ignored. The result also contains diagnostics
for both levels in the `observation_*` and `cycle_*` fields. A table can be
created with `result.to_dataframe()` or
`result.to_dataframe(level="cycle")`.

## Examples

The `examples/examples.ipynb` notebook generates and visualizes:

- a periodic PAR(1) process with additional anomalies,
- an ARMA-background signal with periodic oscillator bursts and anomalies.

Run it from the repository root:

```bash
jupyter lab
```

Then open `examples/examples.ipynb`.

## Structure

```text
periodic_CALM/
├── periodic_CALM/
│   ├── src/
│   │   ├── calm.py
│   │   ├── envelope.py
│   │   └── detector.py
│   └── utils/
├── examples/
│   ├── examples.ipynb
│   └── utils.py
├── tests/
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

This repository contains a self-contained example based only on the package
code, without dependencies on the legacy experimental notebooks.
