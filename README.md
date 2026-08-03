# neuralHMMs — `code/`

Code for training and evaluating **neural networks that learn to infer** the latent
state of switching (hidden Markov / state-space) models, and for comparing them
against near-optimal Bayesian inference.

The core idea (`learn_to_infer`): instead of hand-deriving the Bayesian filter for
a generative model, we train recurrent networks (GRUs) end-to-end so that their
hidden state parameterises the quantities needed for online inference — the
**transition/volatility** term and the **emission** term of the model. The trained
network can then be run on simulated tasks or on real participant data and compared
to the optimal solution obtained by particle filtering.

## Layout

Each task lives in its own folder and follows the same three-file convention:

| File | Role |
| --- | --- |
| `task.py` | Generative model / environment: samples latent states, volatility, emissions, and produces trials. |
| `learn_to_infer.py` | The `Worker` (neural inference model). Builds the transition + emission GRUs, trains them by maximising the marginal likelihood, and exposes `evaluate()` for running inference. |
| `optimality.py` | Near-optimal Bayesian benchmark (particle filter / grid inference) used to score how close the network gets to optimal. |

Alongside these, each folder contains Jupyter notebooks (`*.ipynb`) that drive
training, analysis, and figure generation, plus saved checkpoints, results
(`*.pkl`), and figures.

### Task folders

- **`bandit/`** — Switching two-armed bandit with continuous (Gaussian) emissions and
  a drifting switch probability. `SwitchingBandit` also supports replaying real
  participant trials (`reset_to_participant_task`). Includes `fit_model.py` and
  `slurm.sh` for cluster training.
- **`WP/`** — Probabilistic reversal / prediction task (`probabilistic_task`),
  including "train from scratch" and finetuning experiments.
- **`bandit_WP/`** — Variant combining the bandit and WP setups (`probabilistic_task`).
- **`mastermind/`** — Mastermind-style inference task (`Mastermind`).

### Shared / support

- **`func_utils.py`** — Small shared helpers: `compute_volatility`,
  `compute_emission`, `compute_association`, and stimulus-distortion functions
  (`stimfun_colour`, `stimfun_bandit`).
- **`data/`** — Real behavioural data (RLINF experiment, `.mat` files) and loaders.
  `load_and_process_data.py` (`convert_mat_to_dataframe`) turns the MATLAB output
  into a tidy pandas dataframe; notebooks cover demographics and model fits.
- **`data_stable_volatile/`** — Raw data and MATLAB fitting scripts for the
  stable/volatile version of the experiment.
- **`saved_models/`**, **`*/figures/`**, **`*/results/`** — Trained checkpoints,
  generated figures, and cached results.

## Usage

Most work is done through the notebooks, but the scripts are runnable directly.
Because `learn_to_infer.py` / `optimality.py` import `task` and `func_utils` by
plain name, run them from inside their task folder (or with that folder and `code/`
on `PYTHONPATH`).

Train a bandit inference network:

```bash
cd bandit
python learn_to_infer.py <seed>   # trains a Worker and checkpoints under results/.../saved_models
```

Evaluate / benchmark against the optimal model, then analyse — see
`bandit/learn_to_infer.ipynb` and `bandit/optimality.ipynb` for the typical flow:
build the environment (`SwitchingBandit`), construct a `Worker`, `load_model()`,
reset the environment (`env.reset(...)` or `env.reset_to_participant_task(...)`),
and call `worker.evaluate()`.

## Requirements

Python 3.9. Main dependencies: `torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`,
`h5py`, `tqdm`, `tensorboard`, `sobol_seq`. Training logs are written for
TensorBoard under each task's `results/` directory.
