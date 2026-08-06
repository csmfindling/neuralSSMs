import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.special import expit, logsumexp
from scipy.stats import expon, norm, uniform

# Direct ports of MATLAB stimulus distortion functions (self-contained)
def stimfun_colour(x, alpha, omega):
    # No rounding for full precision
    return np.round(np.tanh(np.exp(alpha) * (np.arctanh(x) - omega)), 2)

def stimfun_bandit(x, alpha, omega):
    # No rounding for full precision
    A = np.exp(0.5 * alpha) * (-1 - omega)
    B = np.exp(-0.5 * alpha) * (1 - omega)
    y = np.where(
        x <= omega, np.exp(0.5 * alpha) * (x - omega), np.exp(-0.5 * alpha) * (x - omega)
    )
    return np.round(-1 + 2 * (y - A) / (B - A), 2)

def upfun(x, h):
    # Numerically stable version of the belief update function
    log_h = np.log((1 - h) / h)
    return x + logsumexp([log_h, -x]) - logsumexp([log_h, x])

def calculate_negative_log_likelihood(params_dict, data_dict):
    """
    Calculates the negative log-likelihood for the given parameters and data.
    This is the core model function.
    """
    # Unpack parameters
    h, alpha, omega, tau = params_dict['h'], params_dict['alpha'], params_dict['omega'], params_dict['tau']
    
    # Unpack data
    trlnum = data_dict['trlnum']
    stim = data_dict['stim']
    resp = data_dict['resp']
    rprv = data_dict['rprv']
    cond = data_dict['cond']
    
    n_trials = len(trlnum)
    efac = data_dict.get('efac', 1.7954)
    peps = 0.1 / n_trials

    xt = np.zeros(n_trials)
    for i in range(n_trials):
        if cond == 0:  # Bandit task
            if rprv[i] == 1:
                evid = stimfun_bandit(stim[i], alpha, omega) * efac
            else: # rprv[i] == 2
                evid = -stimfun_bandit(-stim[i], alpha, omega) * efac
        else:  # Fairy task
            evid = stimfun_colour(stim[i], alpha, omega) * efac

        if trlnum[i] == 1:
            xt[i] = evid
        else:
            xt[i] = evid + upfun(xt[i-1], h)
    
    prob_chose_1 = expit(xt / tau)
    p_chose_1_lapsed = peps + (1 - peps * 2) * prob_chose_1
    ll = np.sum(np.log(np.where(resp == 1, p_chose_1_lapsed, 1 - p_chose_1_lapsed)))
    
    return -ll

def fit_model_inf_simple(dat, fast_optim=False, **kwargs):
    """
    A direct Python port of the MATLAB function fit_model_inf_simple.m.
    Fits a cognitive model to behavioral data.
    """
    # --- 1. Unpack Data and Configuration ---
    config = dat.copy()
    config.update(kwargs)
    
    if fast_optim:
        config['useprior'] = False
    
    trlnum = np.array(config['trlnum'])
    stim = np.array(config['stim'])
    resp = np.array(config['resp'])
    efac = config.get('efac', 1.7954)
    
    # Use pre-calculated rprv if provided, otherwise compute it.
    if 'rprv' in config:
        rprv = np.array(config['rprv'])
    else:
        rprv = np.insert(resp[:-1], 0, 0)
        block_starts = np.where(trlnum == 1)[0]
        for start_idx in block_starts:
            rprv[start_idx] = 1
        valid_prev_indices = np.where(trlnum > 1)[0]
        rprv[valid_prev_indices] = resp[valid_prev_indices - 1]

    # Prepare a clean data dictionary for the likelihood function
    model_data = {
        'trlnum': trlnum, 'stim': stim, 'resp': resp, 'rprv': rprv,
        'cond': config['cond'], 'efac': efac
    }

    use_priors = config.get('useprior', True)

    # --- 2. Define Model Parameters ---
    param_config = {
        'h':     {'bounds': (0.001, 0.999), 'prior': lambda x: uniform.logpdf(x, 0.001, 0.999-0.001)},
        'alpha': {'bounds': (0, 10.0),      'prior': lambda x: expon.logpdf(x, scale=1)},
        'omega': {'bounds': (-1.0, 1.0),    'prior': lambda x: norm.logpdf(x, loc=0, scale=0.1)},
        'tau':   {'bounds': (0.01, 10.0),   'prior': lambda x: expon.logpdf(x, scale=1)}
    }
    
    param_names = ['h', 'alpha', 'omega', 'tau']
    params_to_fit = [p for p in param_names if p not in config]
    fixed_params = {p: config[p] for p in param_names if p in config}
    
    bounds = [param_config[p]['bounds'] for p in params_to_fit]
    priors = [param_config[p]['prior'] for p in params_to_fit]

    # --- 3. Define Objective Function for Optimizer ---
    def neg_log_posterior(p_fit):
        params_dict = dict(zip(params_to_fit, p_fit))
        params_dict.update(fixed_params)
        
        neg_ll = calculate_negative_log_likelihood(params_dict, model_data)
        
        log_prior = 0
        if use_priors:
            for i, prior_fun in enumerate(priors):
                log_prior += prior_fun(p_fit[i])
        
        return neg_ll - log_prior

    # --- 3b. Define Objective with Bounds for optimizers that don't support them ---
    def objective_with_bounds(p_fit):
        for p, (lower, upper) in zip(p_fit, bounds):
            if not (lower <= p <= upper):
                return np.inf
        return neg_log_posterior(p_fit)

    # --- 4. Run Optimization ---
    if fast_optim:
        x0 = [np.mean(b) for b in bounds]
        result = minimize(
            objective_with_bounds,
            x0,
            method='Nelder-Mead',
            options={'maxiter': 2000, 'disp': False},
            tol=0.01
        )
    else:
        result = differential_evolution(
            neg_log_posterior, bounds, maxiter=1000, popsize=15,
            tol=0.01, polish=True, disp=False
        )

    # --- 5. Format and Return Results ---
    if result.success:
        fitted_params = dict(zip(params_to_fit, result.x))
        fitted_params.update(fixed_params)
        fitted_params['neg_log_posterior'] = result.fun
        
        final_params = fitted_params.copy()
        final_params.pop('neg_log_posterior', None)
        fitted_params['neg_log_likelihood'] = calculate_negative_log_likelihood(final_params, model_data)
        
        fitted_params['fit_success'] = True
        return fitted_params
    else:
        message = result.message if result else 'Optimization failed.'
        return {'fit_success': False, 'message': message}

if __name__ == '__main__':
    # Example Usage:
    n_trials_example = 288
    trlnum = np.tile(np.arange(1, 73), 4)
    resp = np.random.randint(1, 3, n_trials_example) # Use 1/2 for resp
    
    example_data = {
        'trlnum': trlnum,
        'stim': np.random.uniform(-1, 1, n_trials_example),
        'resp': resp,
        'cond': 0
    }
    
    print("--- Fitting h and tau (alpha, omega fixed) ---")
    fit_result_partial = fit_model_inf_simple(example_data, alpha=1.0, omega=0.0)
    if fit_result_partial.get('fit_success'):
        print(f"Fit successful: {fit_result_partial}")
    else:
        print(f"Fitting failed: {fit_result_partial.get('message')}")
        
    print("\n--- Fitting all parameters ---")
    fit_result_all = fit_model_inf_simple(example_data)
    if fit_result_all.get('fit_success'):
        print(f"Fit successful: {fit_result_all}")
    else:
        print(f"Fitting failed: {fit_result_all.get('message')}")

    print("\n--- Fitting all parameters (fast optimization) ---")
    fit_result_fast = fit_model_inf_simple(example_data, fast_optim=True)
    if fit_result_fast.get('fit_success'):
        print(f"Fit successful: {fit_result_fast}")
    else:
        print(f"Fitting failed: {fit_result_fast.get('message')}")
