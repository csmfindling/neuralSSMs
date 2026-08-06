# neuralHMMs ù `code/`

Code for training and evaluating **neural networks that learn to infer** the latent
state of switching (hidden Markov / state-space) models, and for comparing them
against near-optimal Bayesian inference.

The core idea (`learn_to_infer`): instead of hand-deriving the Bayesian filter for
a generative model, we train recurrent networks (GRUs) end-to-end so that their
hidden state parameterises the quantities needed for online inference ù the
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

- **`bandit/`** ù Switching two-armed bandit with continuous (Gaussian) emissions and
  a drifting switch probability. `SwitchingBandit` also supports replaying real
  participant trials (`reset_to_participant_task`). Includes `fit_model.py` and
  `slurm.sh` for cluster training.
- **`WP/`** ù Probabilistic reversal / prediction task (`probabilistic_task`),
  including "train from scratch" and finetuning experiments.
- **`bandit_WP/`** ù Variant combining the bandit and WP setups (`probabilistic_task`).
- **`mastermind/`** ù Mastermind-style inference task (`Mastermind`).

### Shared / support

- **`func_utils.py`** ù Small shared helpers: `compute_volatility`,
  `compute_emission`, `compute_association`, and stimulus-distortion functions
  (`stimfun_colour`, `stimfun_bandit`).
- **`data/`** ù Real behavioural data (RLINF experiment, `.mat` files) and loaders.
  `load_and_process_data.py` (`convert_mat_to_dataframe`) turns the MATLAB output
  into a tidy pandas dataframe; notebooks cover demographics and model fits.
- **`data_stable_volatile/`** ù Raw data and MATLAB fitting scripts for the
  stable/volatile version of the experiment.
- **`saved_models/`**, **`*/figures/`**, **`*/results/`** ù Trained checkpoints,
  generated figures, and cached results.

## Algorithm (pseudo-code)

Two GRUs maintain online estimates of the model parameters needed by a Bayesian
filter: a **transition GRU** outputs the switch / volatility probability ?<sub>t</sub>,
and an **emission GRU** outputs the emission distribution p(y | z). Filtering
itself stays closed-form; only those two parameter maps are learned.

### Online inference (`Worker.evaluate`)

At each trial *t*, with filtering messages ?<sub>t?1</sub> ? p(z<sub>t?1</sub>, y<sub>1:t?1</sub>):

```text
h_?, h_e  ? initial RNN states
??        ? uniform over arms

for t = 1 ù T:
    # 1. Map RNN states ? model parameters
    ?_t        ? ?(W_? ù h_?)                  # volatility
    p_gen      ? normalize(?(W_e ù h_e))        # emission pmf over stimulus levels

    # 2. Predict step  (two-state HMM transition)
    p(z_t | y_{1:t?1})  ?  (1 ? ?_t) ù ?_{t?1}  +  ?_t ù flip(?_{t?1})

    # 3. Act, observe emission for both arms
    a_t        ? argmax_z  p(z_t | y_{1:t?1})   # (randomize ties)
    y_t^(0), y_t^(1)  ? feedback for arms 0, 1

    # 4. Update step
    p(y_t | z) ? p_gen[y_t^(z)]
    ?_t        ? p(z_t | y_{1:t?1}) ù p(y_t | z_t)   # unnormalized filtering

    # 5. Update RNNs with a detached observation / belief summary
    h_?  ? GRU_?( log p(y|a_t) ? log p(y|1?a_t) ;  h_? )
    h_e  ? GRU_e( [p?(z*), y^(z*)] ;  h_e )      # z* = MAP predictive belief
```

Returned quantities include the trial-wise ?<sub>t</sub>, emission pmfs, actions,
rewards, and final log-? (used as the training objective).


## Usage

Most work is done through the notebooks, but the scripts are runnable directly.
Because `learn_to_infer.py` / `optimality.py` import `task` and `func_utils` by
plain name, run them from inside their task folder (or with that folder and `code/`
on `PYTHONPATH`).


```bash
cd bandit
python learn_to_infer.py <seed>   # trains a Worker and checkpoints under results/.../saved_models
```

Evaluate / benchmark against the optimal model, then analyse ù see
`bandit/learn_to_infer.ipynb` and `bandit/optimality.ipynb` for the typical flow:
build the environment (`SwitchingBandit`), construct a `Worker`, `load_model()`,
reset the environment (`env.reset(...)` or `env.reset_to_participant_task(...)`),
and call `worker.evaluate()`.

## Requirements

Python 3.9. Main dependencies: `torch`, `numpy`, `scipy`, `pandas`, `scikit-learn`,
`h5py`, `tqdm`, `tensorboard`, `sobol_seq`. Training logs are written for
TensorBoard under each task's `results/` directory.

### Clean setup

```bash
# from code/
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To refresh the lockfile from an existing environment:

```bash
pip freeze > requirements.txt
```
