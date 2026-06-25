# XGB-DQN Project for HVAC Control

## 1. Overview

This project implements a hybrid **XGBoost - Deep Q-Network (XGB-DQN)** framework for HVAC control.

The main idea is:

* **XGBoost** is used to predict indoor temperature variation.
* **DQN** is used to learn a control policy for HVAC actions.
* The control objective is to balance **thermal comfort** and **energy saving**.

The system compares three control scenarios:

1. **Baseline**: AC off, window closed.
2. **Occupant Control**: Actions based on real occupant behavior in the dataset.
3. **XGB-DQN Policy**: Actions selected by the trained DQN agent.

---

## 2. Project Structure

```text
XGB_DQN_Project/
├── Cleaned_data_encode.csv
├── XGB-DQN.ipynb
├── XGB-DQN_upgraded.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── results_xgb_dqn/
│   ├── config.json
│   ├── dqn_q_network.weights.h5
│   ├── state_scaler.pkl
│   ├── xgb_model4_variation_engineered.json
│   ├── xgb_final_metrics.json
│   ├── xgb_feature_importance.csv
│   ├── scenario_summary_metrics.csv
│   ├── scenario_timeseries_records.csv
│   └── ...
├── xgb_metrics.csv
├── evaluation_summary.csv
├── policy_history_24h.csv
├── action_space_table.csv
└── *.png
```

---

## 3. Main Files

| File/Folder               | Description                                                                  |
| ------------------------- | ---------------------------------------------------------------------------- |
| `Cleaned_data_encode.csv` | Encoded and cleaned dataset used for training and simulation                 |
| `XGB-DQN.ipynb`           | Original notebook                                                            |
| `XGB-DQN_upgraded.ipynb`  | Upgraded notebook with improved pipeline, DQN, evaluation, and visualization |
| `results_xgb_dqn/`        | Main output directory containing trained models, metrics, logs, and figures  |
| `xgb_metrics.csv`         | XGBoost evaluation metrics                                                   |
| `evaluation_summary.csv`  | Comparison of Baseline, Occupant Control, and DQN Policy                     |
| `policy_history_24h.csv`  | Action and reward history for 24-hour simulation                             |
| `action_space_table.csv`  | Mapping table of 24 HVAC actions                                             |
| `*.png`                   | Generated plots for model evaluation and scenario comparison                 |

---

## 4. Methodology

### 4.1 XGBoost Model

XGBoost is trained to predict:

```text
Differ_Indoor_Temp
```

This represents the change in indoor temperature between two consecutive time steps.

Instead of directly predicting the next indoor temperature, the system estimates:

```text
Next_Indoor_Temp = Current_Indoor_Temp + Predicted_Differ_Indoor_Temp
```

This model acts as a simulated environment for the DQN agent.

---

### 4.2 State Space

The DQN agent observes the following state variables:

```text
Indoor_Temp
Indoor_RH
Outdoor_Temp
Outdoor_RH
Rain
Cloud
Windspeed
Hour
```

These variables describe the indoor condition, outdoor weather, and time of day.

---

### 4.3 Action Space

The system uses 24 discrete actions.

| Action Range | Meaning                                                    |
| ------------ | ---------------------------------------------------------- |
| `0`          | Window closed, AC off                                      |
| `1 - 11`     | Window closed, AC on, target temperature from 20°C to 30°C |
| `12`         | Window open, AC off                                        |
| `13 - 23`    | Window open, AC on, target temperature from 20°C to 30°C   |

Example:

```text
Action 7  = Window closed, AC on, target temperature 26°C
Action 19 = Window open, AC on, target temperature 26°C
```

---

### 4.4 Reward Function

The reward function combines two objectives:

1. **Thermal comfort**
2. **Energy saving**

The general reward form is:

```text
Reward = beta × (Comfort Reward + Energy Reward)
```

Where:

* `Comfort Reward` penalizes indoor temperature outside the comfort zone.
* `Energy Reward` penalizes AC usage.
* AC usage with an open window receives a larger penalty.
* `beta` is used to focus the reward on working hours.

---

### 4.5 DQN Agent

The DQN agent uses:

* Q-network
* Target network
* Replay buffer
* Epsilon-greedy action selection

The Q-network receives the current state and outputs Q-values for all 24 actions.

```text
Input: 8 state variables
Output: 24 Q-values
```

The agent chooses the action with the highest Q-value during exploitation.

---

## 5. Main Outputs

### 5.1 XGBoost Results

The XGBoost model is evaluated using:

* MAE
* RMSE
* R²

Output files:

```text
xgb_metrics.csv
xgb_true_vs_pred.png
results_xgb_dqn/xgb_final_metrics.json
results_xgb_dqn/xgb_feature_importance.png
```

---

### 5.2 DQN Training Results

The DQN training process produces:

```text
dqn_reward_curve.png
results_xgb_dqn/dqn_loss_curve.png
results_xgb_dqn/dqn_epsilon_curve.png
results_xgb_dqn/dqn_training_log.csv
results_xgb_dqn/dqn_q_network.weights.h5
```

---

### 5.3 Scenario Evaluation

The final policy is compared with Baseline and Occupant Control using:

* Comfort hours
* AC runtime hours
* Window open hours
* Estimated energy consumption
* Estimated electricity cost
* Total reward
* Mean reward

Main output files:

```text
evaluation_summary.csv
policy_history_24h.csv
temperature_comparison_24h.png
ac_energy_comparison_24h.png
dqn_policy_24h.png
results_xgb_dqn/scenario_summary_metrics.csv
results_xgb_dqn/scenario_timeseries_records.csv
```

---

## 6. Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

If Jupyter is not available:

```bash
pip install notebook ipykernel
python -m ipykernel install --user --name xgb-dqn --display-name "Python (XGB-DQN)"
```

---

## 7. How to Run

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```text
XGB-DQN_upgraded.ipynb
```

Run all cells from top to bottom.

---

## 8. Expected Workflow

```text
1. Load and clean dataset
2. Train XGBoost model
3. Evaluate XGBoost performance
4. Define comfort zone, action space, and reward function
5. Build XGB-DQN simulation environment
6. Train DQN agent
7. Simulate Baseline, Occupant Control, and DQN Policy
8. Export metrics, logs, and figures
```

---

## 9. Notes

* The `.venv/` folder should not be committed to Git.
* Generated cache files and Python temporary files should be ignored.
* Large generated result files can be ignored if they can be reproduced by running the notebook.
* If exact package versions are required, use:

```bash
pip freeze > requirements.txt
```

---

## 10. Reference

This project is based on the XGB-DQN idea for HVAC control and energy optimization, following the methodology described in the included research paper:

```text
1-s2.0-S0360132324000398-main (1).pdf
```
