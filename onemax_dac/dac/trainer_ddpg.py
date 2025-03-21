import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm
from onemax_dac.dac import (
    QNetwork,
    Logger,
    Agent,
    evaluate_policy,
    single_run_onell,
    onell_dynamic_theory,
    get_theory_policy,
    plot_policies,
    plot_learning_curve,
)
from joblib import Parallel, delayed
import pandas as pd
from onemax_dac.dac.utils import to_tensor, soft_update
from onemax_dac.configs import TrainingConfig
import json
from copy import deepcopy

class OneMaxDAC_DDPG:
    def __init__(
        self,
        agent,
        actor,
        critic,
        logger: Logger,
        rng: np.random.default_rng,
        ckpt_dir: str,
        training_config: TrainingConfig,
    ):
        """
        OneMaxDAC Trainer
        Args:
            agent: Agent object
            actor: QNetwork object
            critic: QNetwork object
            logger: Logger object
            rng: random number generator
            ckpt_dir: checkpoint directory
            training_config: training configuration
        """

        self.training_config = training_config
        if self.training_config.accelerator == "gpu":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device("cpu")

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.agent = agent
        self.logger = logger
        self.rng = rng
        self.training_config = training_config


        self.actor_target = deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.training_config.learning_rate)
        self.critic_target = deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.training_config.learning_rate)



        self.ckpt_dir = ckpt_dir
        if self.training_config.loss_fn == "MSE":
            self.loss_fnc = F.mse_loss
        else:
            self.loss_fnc = F.smooth_l1_loss

        self.populate()

    def populate(self):
        """
        Populate the replay buffer with random actions
        """
        print("Start populate")

        for _ in tqdm(
            range(self.training_config.warmup_steps), desc="Populating Buffer", ncols=100
        ):

            self.agent.play_step(
                net=self.actor,
                shift=0,
                random_choice=True,
                device=self.device,
            )

        if "shifting" in self.agent.env.reward_choice:
            if self.training_config.fixed_shift:
                self.shift = float(self.training_config.fixed_shift)
            else:
                self.shift = -self.agent.replay_buffer.get_reward_stats(mode="median") / 5
        else:
            self.shift = 0

        self.logger.log_json(
            phase="settings",
            shift=self.shift,
            action_choices=self.agent.env.action_choices,
        )

    def training_step(self, batch_size: int = 2048):
        """
        Perform a single training step
        Args:
            batch_size: batch size for training
        """





        data_batch = self.agent.replay_buffer.random_next_batch(
            batch_size,
        )
        (
            batch_states,
            batch_actions,
            batch_next_states,
            batch_rewards,
            batch_terminal_flags,
        ) = (
            to_tensor(data_batch[0], device=self.device),
            to_tensor(data_batch[1], device=self.device),
            to_tensor(data_batch[2], device=self.device),
            to_tensor(data_batch[3], device=self.device),
            to_tensor(data_batch[4], device=self.device),
        )



        target_q = self.critic_target(batch_next_states, self.actor_target(batch_next_states))


        target_q = batch_rewards.unsqueeze(1) + ((1 - batch_terminal_flags.unsqueeze(1)) * self.training_config.gamma * target_q).detach()

        current_q = self.critic(batch_states, batch_actions)

        critic_loss = F.mse_loss(current_q, target_q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -self.critic(batch_states, self.actor(batch_states)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        soft_update(self.critic, self.critic_target, self.training_config.tau)
        soft_update(self.actor, self.actor_target, self.training_config.tau)

        return actor_loss, critic_loss


    def learn(self, verbose: int = 1):

        training_steps = self.training_config.max_steps - self.training_config.warmup_steps
        progress_bar = tqdm(range(training_steps), ncols=200, disable=not verbose)

        best_val_rt = np.inf
        for step in progress_bar:
            self.agent.play_step(
                net=self.actor,
                shift=self.shift,
                random_choice =False,
                device=self.device,
            )

            actor_loss, critic_loss = self.training_step(
                batch_size=self.training_config.batch_size,
            )


            if step % self.training_config.eval_interval == 0:
                action_indices, parameters, runtimes, _, _ = evaluate_policy(
                    net=self.actor,
                    env=self.agent.env,
                    n_eval_episodes=self.training_config.n_eval_episodes,
                    num_workers=self.training_config.num_workers,
                    init_obj_rate=self.agent.env.init_obj_rate,
                    verbose=False,
                    verbose_tag="[Testing]",
                    device=self.device,
                )
                policy = [self.agent.env.action_choices[idx] for idx in action_indices]
                self.logger.log_json(
                    phase="trainval",
                    episode=self.agent.total_episodes,
                    step=step + self.training_config.warmup_steps,
                    policy=policy,
                    parameters=parameters,
                    runtimes=runtimes,
                )

                mean_val_rt = np.mean(runtimes)
                if mean_val_rt < best_val_rt:
                    best_val_rt = mean_val_rt
                    torch.save(self.actor.state_dict(), os.path.join(self.ckpt_dir, "best.pt"))
                self.logger.update(
                    step=step + self.training_config.warmup_steps,
                    shift=self.shift,
                    actor_loss=actor_loss,
                    critic_loss=critic_loss,
                    best_val_rt=best_val_rt,
                )
                progress_bar.set_description(f"[Training]: {self.logger}")

        self.test(k=5, n_test_episodes=1000, verbose=verbose)
        self.visualize()
        self.logger.close()

    def __repr__(self):
        return "onemaxdac"

    def test(self, k: int = 5, n_test_episodes: int = 1000, verbose: int = -1):
        """
        Evaluate the continuous and discrete theory and top-k policies
        Args:
            k: number of top-k policies to evaluate
            n_test_episodes: number of test episodes
            verbose: verbosity level
        """
        json_logdata = json.load(open(os.path.join(self.ckpt_dir, "evaluations.json")))
        trainval_data = pd.DataFrame(json_logdata["trainval"])
        runtimes = trainval_data["runtimes"].tolist()
        mean_runtimes = [np.mean(runtime) for runtime in runtimes]
        top_k_min_indices = np.argsort(mean_runtimes)[:k]
        top_k_parameters = trainval_data.loc[top_k_min_indices, "parameters"].tolist()
        top_k_policies = trainval_data.loc[top_k_min_indices, "policy"].tolist()
        top_k_steps = trainval_data.loc[top_k_min_indices, "step"].tolist()
        init_obj_rate = self.agent.env.init_obj_rate
        problem_size = self.agent.env.n
        cutoff = int(0.8 * problem_size * problem_size)

        continuous_runtimes = Parallel(n_jobs=self.training_config.num_workers)(
            delayed(onell_dynamic_theory)(
                n=self.agent.env.n,
                discrete_portfolio=[],
                seed=i,
                cutoff=cutoff,
                init_obj_rate=init_obj_rate,
            )
            for i in tqdm(
                range(n_test_episodes),
                desc="[Evaluate Continuous Theory]",
                disable=not verbose,
                ncols=100,
            )
        )
        cont_policy, cont_parameters = get_theory_policy(
            problem_size=problem_size, action_choices=[]
        )
        self.logger.log_json(
            phase="test",
            method="continuous_theory",
            step=0,
            policy=cont_policy,
            parameters=cont_parameters,
            mean_runtime=np.mean(continuous_runtimes),
            std_runtime=np.std(continuous_runtimes),
            runtimes=continuous_runtimes,
        )
        discrete_runtimes = Parallel(n_jobs=self.training_config.num_workers)(
            delayed(onell_dynamic_theory)(
                n=self.agent.env.n,
                discrete_portfolio=self.agent.env.action_choices,
                seed=i,
                cutoff=cutoff,
                init_obj_rate=init_obj_rate,
            )
            for i in tqdm(
                range(n_test_episodes),
                desc="[Evaluate Discrete Theory]",
                disable=not verbose,
                ncols=100,
            )
        )
        disc_policy, disc_parameters = get_theory_policy(
            problem_size=problem_size, action_choices=self.agent.env.action_choices
        )
        self.logger.log_json(
            phase="test",
            method="discrete_theory",
            step=0,
            policy=disc_policy,
            parameters=disc_parameters,
            mean_runtime=np.mean(discrete_runtimes),
            std_runtime=np.std(discrete_runtimes),
            runtimes=discrete_runtimes,
        )

        for idx, parameters in enumerate(top_k_parameters):
            outputs = Parallel(n_jobs=self.training_config.num_workers)(
                delayed(single_run_onell)(
                    n=self.agent.env.n,
                    oll_parameters=parameters,
                    seed=i,
                    cutoff=cutoff,
                    init_obj_rate=init_obj_rate,
                )
                for i in tqdm(
                    range(n_test_episodes),
                    desc="[Testing Top-K Policies]",
                    disable=not verbose,
                    ncols=100,
                )
            )
            runtimes = [output[0] for output in outputs]
            self.logger.log_json(
                phase="test",
                method="dac",
                step=top_k_steps[idx],
                policy=top_k_policies[idx],
                parameters=parameters,
                mean_runtime=np.mean(runtimes),
                std_runtime=np.std(runtimes),
                runtimes=runtimes,
            )

    def visualize(self):
        """
        Plot the training curve and best policy
        """
        json_logdata = json.load(open(os.path.join(self.ckpt_dir, "evaluations.json")))
        test_data = pd.DataFrame(json_logdata["test"])
        best_dac_policy = test_data.iloc[
            test_data[test_data["method"] == "dac"]["mean_runtime"].idxmin()
        ]["policy"]
        continuous_policy = test_data[test_data["method"] == "continuous_theory"]["policy"].values[
            0
        ]
        discrete_policy = test_data[test_data["method"] == "discrete_theory"]["policy"].values[0]
        policies = {
            "continuous": continuous_policy,
            "discrete": discrete_policy,
            "dac": best_dac_policy,
        }
        plot_policies(
            problem_size=self.agent.env.n,
            policies=policies,
            save_dir=self.ckpt_dir,
        )
        plot_learning_curve(
            json_logdata=json_logdata,
            save_dir=self.ckpt_dir,
            baseline="discrete_theory",
            display_hr=False,
        )
