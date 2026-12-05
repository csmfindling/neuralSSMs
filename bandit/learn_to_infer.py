import numpy as np
import torch
torch.set_num_threads(1)
import sys
from task import SwitchingBandit
from torch.utils import tensorboard
import os
from func_utils import compute_volatility, compute_emission
from fit_model import stimfun_colour, stimfun_bandit
from task import volatility_distribution, volatility_around_prior

def get_slope(data):
    """
    Calculates the slope of a linear regression with an intercept, but only returns the slope.

    Args:
        data (torch.Tensor): A 3D tensor of shape (batch, time, features).

    Returns:
        torch.Tensor: A 2D tensor of shape (batch, time) containing the slopes.
    """
    n_features = data.shape[-1]
    x = torch.arange(n_features, device=data.device, dtype=data.dtype)
    sum_x = torch.sum(x)
    sum_y = torch.sum(data, dim=-1)
    sum_x_squared = torch.sum(x ** 2)    
    x_reshaped = x.view(1, 1, -1)
    sum_xy = torch.sum(data * x_reshaped, dim=-1)
    denominator = n_features * sum_x_squared - sum_x ** 2
    numerator = n_features * sum_xy - sum_x * sum_y

    return numerator / denominator

class Worker(torch.nn.Module):
    def __init__(
            self, game, model_path, model_name, num_units=32, init_type="xavier", optimizer="Adam", episode_count_max=5e4,
            rnn_type="GRU", input_type='logodds', vol_prior=False
        ):
        assert input_type in ['reward', 'logodds']
        super().__init__()        
        self.vol_prior = vol_prior
        self.model_path = model_path
        self.env = game
        self.episode_rewards = []
        self.init_type = init_type
        self.episode_count_max = episode_count_max
        self.input_type = input_type
        self.model_name = model_name + "_init_{0}_optim_{1}_episodeNbMax_{2}_numUnits_{3}_rnnType_{4}_inputType_{5}".format(
            self.init_type, optimizer, int(self.episode_count_max), num_units, rnn_type, input_type
        )
        self.lambda_param = 10
        if vol_prior:
            # per-agent prior, both drawn from the seeded RNG: location m ~ Exp(lambda) on [0.01, 0.7], tightness nu_std from {0.1, 0.3, 0.5}
            self.sampled_vol_prior = volatility_distribution(lambda_param=self.lambda_param, low_bound=0.01, upp_bound=0.7)
            self.nu_std = float(np.random.choice([0.05, 0.7])) #float(np.random.choice([0.1, 0.3, 0.5]))
            self.model_name += f"_m_{self.sampled_vol_prior}_nuStd_{self.nu_std}".replace('.', '_')
            batch = f"_participantVariability_lambda_{self.lambda_param}_nuStdSampled"
            self.model_path += batch
            self.summary_writer = tensorboard.SummaryWriter(f"results/source/trainings_fullRNN{batch}/" + str(self.model_name))
        else:
            self.summary_writer = tensorboard.SummaryWriter("results/source/trainings_fullRNN/" + str(self.model_name))

        self.nb_units = num_units        

        # transition RNN
        if rnn_type == "RNN":
            self.gru_transition = torch.nn.RNN(input_size=1, hidden_size=self.nb_units, batch_first=True, bias=True)
        else:
            self.gru_transition = torch.nn.GRU(input_size=1, hidden_size=self.nb_units, batch_first=True, bias=True)
        self.W_output_transition = torch.nn.Parameter(torch.zeros(self.nb_units, 1))
        self.initial_rnn_transition = torch.nn.Parameter(torch.ones(1, 1, self.nb_units) * -1)

        # emission RNN
        self.nb_emission_levels = 201
        self.W_output_emission = torch.nn.Parameter(torch.zeros(self.nb_units, self.nb_emission_levels))
        self.gru_emission = torch.nn.GRU(input_size=2, hidden_size=self.nb_units, batch_first=True, bias=True)
        self.initial_rnn_emission = torch.nn.Parameter(torch.zeros(1, 1, self.nb_units))

        with torch.no_grad():
            # transition RNN
            for name, param in self.gru_transition.named_parameters():
                if 'weight' in name:
                    torch.nn.init.xavier_uniform_(param)
            self.W_output_transition[:] = 0 # make this a positive number so that volatility at time 0 is null

            # emission RNN
            for name, param in self.gru_emission.named_parameters():
                if 'weight' in name:
                    torch.nn.init.xavier_uniform_(param)
            torch.nn.init.xavier_uniform_(self.W_output_emission)
        
        self.optimizer = torch.optim.RMSprop(
            [self.W_output_transition, self.W_output_emission] +  list(self.gru_transition.parameters()) + list(self.gru_emission.parameters()), 
            lr=1e-3
        )
    
    def evaluate(self, rnn_state_transition=None, rnn_state_emission=None, update_state=True, use_ground_truth=False, use_participant_actions=False):
        """
        Evaluates the model by running forward passes and optionally returning rewards
        
        Args:
            num_trials: Number of parallel trials to run
            num_steps: Number of steps per sequence
        """
        nb_tasks = self.env.n_tasks
        # Initialize RNN state
        rnn_state_transition = rnn_state_transition if rnn_state_transition is not None else self.initial_rnn_transition.tile(1, nb_tasks, 1)
        rnn_state_emission = rnn_state_emission if rnn_state_emission is not None else self.initial_rnn_emission.tile(1, nb_tasks, 1)
        log_alphas = torch.ones([self.env.n_tasks, self.env.n_arms]) * np.log(0.5)

        # pre-compute parameters
        params_transition = torch.zeros([self.env.n_tasks, self.env.n_trials])
        params_emission = torch.zeros([self.env.n_tasks, self.env.n_trials, self.nb_emission_levels])
        log_predict_probs_all_trials = torch.ones([self.env.n_tasks, self.env.n_trials, self.env.n_arms]) * np.log(0.5)
        all_actions = torch.zeros([self.env.n_tasks, self.env.n_trials])
        all_rewards = torch.zeros([self.env.n_tasks, self.env.n_trials])
        rnn_state_transitions = np.zeros([self.env.n_tasks, self.env.n_trials, self.nb_units])
        rnn_state_emissions = np.zeros([self.env.n_tasks, self.env.n_trials, self.nb_units])

        # evaluate for each trial
        for i_trial in range(self.env.n_trials):
            if self.env.agent_type == 'participant' and i_trial > 0:
                if self.env.trlnum[i_trial] == 1 and i_trial > 0:
                    log_alphas = torch.ones([self.env.n_tasks, self.env.n_arms]) * np.log(0.5)                
                    rnn_state_transition = self.initial_rnn_transition.tile(1, nb_tasks, 1)
                    rnn_state_emission = self.initial_rnn_emission.tile(1, nb_tasks, 1)
                    
            # compute volatility parameters
            if use_ground_truth:
                vol = torch.tensor(self.env.nu[i_trial])
                logvol, log_1_minus_vol = vol.log(), torch.log1p(-vol)
            else:
                logvol, log_1_minus_vol = compute_volatility(rnn_state_transition, self.W_output_transition, _return_exp=False)
            
            log_predict_probs = torch.stack([
                torch.logaddexp(log_alphas[:, 0] + log_1_minus_vol, log_alphas[:, 1] + logvol),
                torch.logaddexp(log_alphas[:, 1] + log_1_minus_vol, log_alphas[:, 0] + logvol)
            ]).T # p(z_t , y_{1:(t-1)}) = \sum_s p(z_t | z_{t-1}=s) • p(z_{t-1}=s, y_{1:(t-1)})

            if log_predict_probs.isnan().any() or rnn_state_transition.isnan().any() or self.W_output_transition.isnan().any():
                import ipdb; ipdb.set_trace()

            if self.env.agent_type == 'participant':
                if use_participant_actions:
                    # replay the participant's own choice (env.selected_actions, set in reset_to_participant_task)
                    selected_action = self.env.selected_actions[:, i_trial]
                else:
                    selected_action = (
                        log_predict_probs.argmax(dim=1)
                    ).detach().numpy()

                stimfun = stimfun_colour if self.env.condition_index == 1 else stimfun_bandit
                outcome_of_selected_action = (
                    (selected_action == 0) * self.env.feedback_arm0[:, i_trial] + (selected_action == 1) * self.env.feedback_arm1[:, i_trial]
                )

                if self.participant_params is None:
                    distorted_arm0 = self.env.feedback_arm0[:, i_trial]
                    distorted_arm1 = self.env.feedback_arm1[:, i_trial]
                else:
                    distorted_arm0 = stimfun(self.env.feedback_arm0[:, i_trial], self.participant_params['alpha'], self.participant_params['omega'])
                    distorted_arm1 = stimfun(self.env.feedback_arm1[:, i_trial], self.participant_params['alpha'], self.participant_params['omega'])
                
                if (self.env.stimulus_range[:, None] == distorted_arm0[None]).sum() != 1 or (self.env.stimulus_range[:, None] == distorted_arm1[None]).sum() != 1:
                    import ipdb; ipdb.set_trace()

                idx_arm0 = np.argmax(self.env.stimulus_range[:, None] == distorted_arm0[None], axis=0)
                idx_arm1 = np.argmax(self.env.stimulus_range[:, None] == distorted_arm1[None], axis=0)
                feedback_arm0 = distorted_arm0
                feedback_arm1 = distorted_arm1
            else:
                # select action
                selected_action = (
                    (log_predict_probs[:, 0] == log_predict_probs[:, 1]) * torch.randint(high=2, size=(nb_tasks,)) + 
                    (log_predict_probs[:, 0] != log_predict_probs[:, 1]) * log_predict_probs.argmax(dim=1)
                )

                # pull arm and get reward
                reward = self.env.pullArm(selected_action)              
                idx_arm0 = self.env.idx_arm0[:, i_trial]
                idx_arm1 = self.env.idx_arm1[:, i_trial]
                feedback_arm0 = self.env.feedback_arm0[:, i_trial]
                feedback_arm1 = self.env.feedback_arm1[:, i_trial]

            # compute emission probabilities
            p_gen = compute_emission(rnn_state_emission, self.W_output_emission)
            proba_emission_arm0 = p_gen[:, torch.arange(self.env.n_tasks), idx_arm0]
            proba_emission_arm1 = p_gen[:, torch.arange(self.env.n_tasks), idx_arm1]
            emission_probs = torch.stack([proba_emission_arm0, proba_emission_arm1]).squeeze(axis=1).T

            # compute log alphas
            log_alphas = log_predict_probs + emission_probs.log() # p(z_t , y_{1:t}) = p(z_t , y_{1:(t-1)}) • p(y_t | z_t)
            log_predict_probs_all_trials[:, i_trial] = log_predict_probs

            # Update RNN states
            if update_state:
                # update transition RNN state
                input_state = (
                    emission_probs[torch.arange(self.env.n_tasks), selected_action].log() -  emission_probs[torch.arange(self.env.n_tasks), 1 - selected_action].log()
                ).float().detach()
                _, rnn_state_transition = self.gru_transition(input_state.unsqueeze(-1).unsqueeze(-1), rnn_state_transition)

                # update emission RNN state
                pfiltering = (log_predict_probs - torch.logsumexp(log_predict_probs, dim=-1, keepdims=True))
                if self.env.agent_type == 'participant':
                    selected_pfiltering = pfiltering.argmax(dim=1)
                else:
                    selected_pfiltering = ( 
                        (pfiltering[:, 0] == pfiltering[:, 1]) * torch.randint(high=2, size=(nb_tasks,)) + 
                        (pfiltering[:, 0] != pfiltering[:, 1]) * pfiltering.argmax(dim=1)
                    )

                    assert (
                        (torch.from_numpy(self.env.feedback_arm0[:, i_trial]).unsqueeze(0) * (1 - 2 * selected_pfiltering)) == 
                        torch.from_numpy(feedback_arm0).unsqueeze(0) * (selected_pfiltering == 0) + torch.from_numpy(feedback_arm1).unsqueeze(0) * (selected_pfiltering == 1)
                    ).all()
                
                input_state = torch.vstack(
                    (
                        pfiltering[torch.arange(self.env.n_tasks), selected_pfiltering].unsqueeze(-1).T.exp(),
                        torch.from_numpy(feedback_arm0).unsqueeze(0) * (selected_pfiltering == 0) + torch.from_numpy(feedback_arm1).unsqueeze(0) * (selected_pfiltering == 1),
                    )
                ).float().detach()
                _, rnn_state_emission = self.gru_emission(input_state.T.unsqueeze(1), rnn_state_emission)

            # compute parameters            
            params_transition[:, i_trial] = compute_volatility(rnn_state_transition, self.W_output_transition, _return_exp=True)
            params_emission[:, i_trial] = compute_emission(rnn_state_emission, self.W_output_emission)
            rnn_state_transitions[:, i_trial] = rnn_state_transition.detach().numpy()
            rnn_state_emissions[:, i_trial] = rnn_state_emission.detach().numpy()
            all_actions[:, i_trial] = selected_action if self.env.agent_type == 'nSSM' else torch.from_numpy(selected_action)
            all_rewards[:, i_trial] = reward if self.env.agent_type == 'nSSM' else torch.from_numpy(outcome_of_selected_action)
                
        return {
            'rnn_state_transition': rnn_state_transition,
            'rnn_state_emission': rnn_state_emission,
            "rnn_state_transitions": rnn_state_transitions,
            "rnn_state_emissions": rnn_state_emissions,
            'params_transition': params_transition,
            'params_emission': params_emission,
            'log_alphas': log_alphas,
            'actions': all_actions,
            'rewards': all_rewards,
            "log_predict_probs_all_trials": log_predict_probs_all_trials,
        }

    def load_model(self, nb_episodes=None):
        nb_episodes = nb_episodes if nb_episodes is not None else self.episode_count_max
        model_dir = f"{self.model_path}/{self.model_name}"
        model_file = f"{model_dir}/model-{int(nb_episodes)}.pth"
        self.load_state_dict(torch.load(model_file))

    def train(self, nb_tasks=100, start_episode=0):
        """
        Main training/evaluation loop

        Args:
            nb_tasks: Number of parallel tasks per episode
            start_episode: episode to resume from (call load_model(start_episode) first); checkpoints and logs continue from there
        """
        episode_count = start_episode
        while episode_count <= self.episode_count_max:  # stopping criterion moved to loop condition
            # reset environment
            if self.vol_prior:
                nus = np.array([volatility_around_prior(self.sampled_vol_prior, log_sd=self.nu_std) for _ in range(nb_tasks)])
            else:
                nus = None
            self.env.reset(nb_tasks=nb_tasks, nus=nus)

            # evaluate model
            result = self.evaluate()
            
            # slopes = get_slope(result["params_emission"]).mean(axis=1)
            # slope_loss = torch.relu(-probabilities_feedback.mean(axis=-1)).sum() * 1e6 # torch.relu(-slopes).mean() * 1e5
            slope_loss = torch.relu(result['params_emission'][:, :, :100].sum(axis=-1) - 0.5).sum() * 1e6
            marginal_loss = -torch.logsumexp(result["log_alphas"], dim=1).mean()
            total_loss = marginal_loss + slope_loss
            
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            
            correct = result['rewards'].float().mean()

            self.episode_rewards.append(correct)

            # Periodic evaluation and logging
            if episode_count % 10 == 0 and episode_count != 0:
                
                # Save model checkpoint
                if episode_count % 500 == 0:
                    model_dir = f"{self.model_path}/{self.model_name}"
                    os.makedirs(model_dir, exist_ok=True)
                    model_file = f"{model_dir}/model-{episode_count}.pth"
                    torch.save(self.state_dict(), model_file)
                    print("Saved Model")
                
                # Log metrics
                mean_reward = np.mean(self.episode_rewards[-10:])
                
                self.summary_writer.add_scalar(
                    "Train/Reward_train_A", 
                    float(mean_reward), 
                    episode_count
                )

                self.summary_writer.add_scalar(
                    "Train/Slope_Loss",
                    float(slope_loss.detach().numpy()),
                    episode_count
                )

                self.summary_writer.add_scalar(
                    "Train/marginal_loss",
                    float(marginal_loss.detach().numpy()),
                    episode_count
                )

                self.summary_writer.add_scalar(
                    "Train/NegLogLikelihood_Loss",
                    float(total_loss.detach().numpy()),
                    episode_count
                )

                self.summary_writer.flush()
            
            episode_count += 1


if __name__ == "__main__":
    try:
        index = int(sys.argv[1])
    except:
        index = 22

    from learn_to_infer import Worker
    import numpy as np
    import torch
    from task import SwitchingBandit
    import time

    np.random.seed(index)
    torch.manual_seed(index)

    self = Worker(
        SwitchingBandit(),
        "results/source/saved_models",
        "banditGRU_id{0}".format(index),
        vol_prior=True
    )
    
    # resume from a checkpoint: load the weights, reseed so the task sequence does not repeat the first run, continue the episode count
    self.train()
    self.load_model()
    
    ffs = [0.05] * 500 + [0.3] * 500

    self.env.reset(nb_tasks=1000, ffs=ffs)
    start_time = time.time()
    result = self.evaluate(use_ground_truth=False)
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    estimated_false_positive_rate = result['params_emission'][:, -1, :101].sum(axis=-1)
    print(estimated_false_positive_rate[:500].mean())
    print(estimated_false_positive_rate[500:].mean())
