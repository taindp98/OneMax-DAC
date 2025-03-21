import random

from onemax_dac.dac import ReplayBuffer
from onemax_dac.theory_env import OneMax
from torch import Tensor, nn
import numpy as np
import torch
from typing import Tuple
from onemax_dac.dac.utils import to_tensor


class Agent_DDPG:
    def __init__(
        self, env: OneMax, replay_buffer: ReplayBuffer, rng=np.random.default_rng()
    ) -> None:
        """Base Agent class handling the interaction with the environment.

        Args:
            env: training environment
            replay_buffer: replay buffer storing experiences
            rng: random number generator
        """
        self.env = env
        self.replay_buffer = replay_buffer
        self.state, _ = self.env.reset()
        self.rng = rng
        self.total_episodes = 0
        self.max_action = env.n

    def get_action(self, x: np.ndarray, net, random_choice, device=torch.device("cpu")) -> int:
        """
        Simple helper to get action epsilon-greedy based on observation x
        """


        if(random_choice):

            random_action = random.randint(0,self.max_action-1)

            return random_action

        else:

            input = x + np.random.normal(0, self.max_action * 0.1, size=1)
            output = net(to_tensor(input, device))
            action = output.clip(0, self.max_action)

            return int(action.item())


    @torch.no_grad()
    def play_step(
        self,
        net: nn.Module,
        shift: int = 0,
        random_choice = False,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[float, bool]:
        """Carries out a single interaction step between the agent and the environment.

        Args:
            net: DQN network
            epsilon: value to determine likelihood of taking a random action

        Returns:
            reward, done

        """
        action = self.get_action(self.state, net, random_choice, device)


        new_state, reward, _, done, _ = self.env.step(
            action_index=action,
            shift=shift,
        )

        self.replay_buffer.add_transition(self.state, action, new_state, reward, done)
        self.state = new_state
        if done:
            self.state, _ = self.env.reset()
            self.total_episodes += 1
        return reward, done
