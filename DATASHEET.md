# Data sheet

Author: Dimitri Sabra

1. **Source:** simulated by `failure_ai/simulator.py` with the frozen settings in `configs/simulator.json` (seed 42). No external data.
2. **Licence / consent:** my own code and my own simulated data. No personal data, no people, no real machines.
3. **Size:** 500 virtual machines, up to 300 time steps, 4 sensors (temperature, vibration, speed, current). Split by machine: 350 train, 75 validation, 75 test. About 10% of the windows are "at risk". The exact counts are written to `results/data_summary.json`.
4. **Labelling:** automatic. A window is "at risk" when the hidden wear of the machine reaches its failure limit within the next 24 steps. The model never sees the wear, only the noisy sensors.
5. **Known limitation:** the data is simulated, so the results show how the methods behave on my simulator, not on real machines. The simulator was frozen before any network was trained.

## Plots

- `results/plots/machine_examples.png`: a machine that stays normal and a machine that fails, with the hidden wear below.
- `results/plots/class_balance.png`: normal and at-risk windows in each split.
- `results/plots/sample_windows.png`: random normal and at-risk windows for each sensor.
