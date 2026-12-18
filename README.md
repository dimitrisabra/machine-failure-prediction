# AI System for Predicting Machine Failures

Author: Dimitri Sabra, Master in Artificial Intelligence, Programming for AI and ML (USJ - ESIB)

## The idea in 5 lines

1. A virtual machine has four sensors: temperature, vibration, speed and current.
2. Its failure is driven by a hidden wear state that the sensors only show indirectly and with noise.
3. A small 1-D CNN (PyTorch) reads the last 30 readings and says "normal" or "at risk" (failure within 24 steps).
4. Hypothesis: 30 readings beat 1 reading, because wear shows up as a trend and not as one big value.
5. My twist: my own simulator, a robustness test (noise, a sensor switched off) and sensor dropout during training.

## Install

Python 3.10 or newer (Python 3.12 is recommended for the pinned dependencies). A GPU is not needed; everything runs on a laptop CPU.

```
pip install -r requirements.txt
```

## Run

Main experiment (generates the data once, trains everything, writes all tables and plots):

```
python run_experiment.py --config configs/main.json
```

Only the data and the data plots:

```
python generate_data.py
```

Tests:

```
pytest
```

Demo (loads the saved model `results/checkpoints/demo_model.pt`, simulates a new machine and shows the risk step by step):

```
python -m demo.run_demo --fault bearing
python -m demo.run_demo --fault overheating --noise 0.5
python -m demo.run_demo --fault electrical --sensor-off vibration
python -m demo.run_demo --csv my_readings.csv
```

The CSV needs the columns `temperature,vibration,speed,current` and at least 30 rows. Add `--no-show` if no window can be opened: the plot is always saved to `results/demo_output.png`, and the text report is printed in the terminal.

![Demo output](results/demo_output.png)

## Project layout

```
configs/            JSON settings: simulator.json (frozen) and main.json
failure_ai/         the code (all classes)
tests/              pytest tests
demo/               the prototype
data/               generated data, machines.json (parameters of every machine), splits.json
results/            tables, plots, checkpoints, logs
report/report.pdf   final report
Machine_Failure_Prediction_Dimitri_Sabra.pptx   presentation slides
run_experiment.py   one command for the main experiment
generate_data.py    data only
DATASHEET.md        five lines about the data
```

## How the code is organised

| Part | Classes and files |
|---|---|
| Simulator | `Machine` (one virtual machine, parameters in a dictionary), abstract `Fault` with `BearingFault`, `OverheatingFault`, `ElectricalFault`, and `Simulator` (all machines at once with tensors) |
| Data | `SensorDataset` (own `Dataset`, windows of shape `(N, 4, 30)`), `split_machines`, `check_no_overlap` (sets) |
| Models | abstract `FailurePredictor` with `AlwaysNormalPredictor`, `ThresholdPredictor`, `TrendPredictor`, `CnnPredictor` (which holds the `FailureCnn` module) |
| Training | `Trainer`: own loop with `zero_grad`, `backward`, `step`, class weights, validation every epoch, best checkpoint |
| Evaluation | `Evaluator`: F1, precision, recall, warning time, false alarms per machine, error analysis |
| Twist | `SensorDropout`, `add_noise`, `switch_off_sensor` in `robustness.py` |
| Experiments | `ExperimentRunner` reads a JSON file, builds the objects and calls them. The experiment code only uses the common `FailurePredictor` interface |

## The simulator

- Every machine has a hidden wear that grows with random steps. The machine fails when the wear reaches its own failure limit, so the failure time is random.
- Every machine is different: initial wear, wear speed, failure limit, sensor offsets, load pattern and fault type (bearing, overheating or electrical).
- The sensors show the wear only through the fault type, plus the load, the offsets and noise. The label is never computed from the sensor values.
- Shapes: readings `(machines, 4, steps)`, labels `(machines, steps)`, windows `(N, 4, window)` = (samples, sensors, time).
- The settings are frozen in `configs/simulator.json`. The data is generated once and saved in `data/simulated_data.pt`. If the settings change afterwards, the code refuses to run, so the simulator cannot be adjusted after seeing results.

## Experiments

All results are mean ± standard deviation over 3 seeds (0, 1, 2), on the test machines. The decision threshold is chosen on the validation machines only.

| Name | What it is |
|---|---|
| `always_normal` | never raises an alarm |
| `threshold` | alarm on the last reading of the best single sensor |
| `trend` | alarm when the slope of temperature or vibration over 30 readings is too high |
| `cnn_w1`, `cnn_w10`, `cnn_w30` | the same CNN with windows of 1, 10 and 30 readings |
| `cnn_w30_no_dropout` | ablation: the same CNN without sensor dropout |

Metrics: F1, precision and recall on the "at risk" class; warning time (steps between the first alarm in the at-risk period and the failure, for the machines where an alarm came); detection rate (share of failing machines with an alarm in the at-risk period); false alarms per machine (alarms that start while the machine is labelled normal).

Robustness tests, fixed in `configs/main.json` before training: extra noise of level 0.25, 0.5 and 1.0 on the normalised inputs, and one sensor at a time (temperature, vibration, speed or current) replaced by its training mean.

Success criterion written before the experiments: the CNN with 30 readings must beat the best baseline by at least 0.10 F1, with a gap larger than the standard deviation.

## Results

After a run, everything is in `results/`:

- `results_table.md`: main table (mean ± std over 3 seeds)
- `robustness_table.md`: F1 under noise and with a sensor switched off
- `verdict.md`: is the success criterion met
- `error_analysis.md`: 10 wrong predictions, grouped
- `runs.json`: every single run (model, window, seed, metrics, loss history)
- `plots/`: data plots, loss curves, F1 comparison, robustness

![F1 comparison](results/plots/f1_comparison.png)
![Loss curves](results/plots/loss_curves.png)
![Robustness](results/plots/robustness.png)

## Limits

This is a student project on simulated data. It is not a safety system and says nothing about real machines.
