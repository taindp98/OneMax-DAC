import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import create_mlp
import torch.nn.functional as F

class Actor(torch.nn.Module):

    def __init__(self, state_dimension, action_dimension, max_action):
        super(Actor, self).__init__()
        self.l1 = torch.nn.Linear(state_dimension, 50)
        self.l2 = torch.nn.Linear(50, 50)
        self.l3 = torch.nn.Linear(50, action_dimension)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.sigmoid(self.l3(a))


class Critic(torch.nn.Module):

    def __init__(self, state_dimension, action_dimension):
        super(Critic, self).__init__()
        self.l1 = torch.nn.Linear(state_dimension + action_dimension, 200)
        self.l2 = torch.nn.Linear(200, 100)
        self.l3 = torch.nn.Linear(100, 1)

    def forward(self, state, action):

        if(action.dim() == 1):
            action = action.unsqueeze(1)

        q = F.relu(self.l1(torch.cat([state,action ], 1)))
        q = F.relu(self.l2(q))
        return self.l3(q)


class QNetwork(nn.Module):
    """
    Action-Value (Q-Value) network for DQN
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        activation_fn=nn.ReLU,
        net_arch: list = [50, 50],
    ):
        """
        :param state_dim: Dimension of state space
        :param action_dim: Dimension of action space
        :param activation_fn: Activation function
        :param net_arch: Network architecture
        """
        super(QNetwork, self).__init__()
        q_net = create_mlp(
            input_dim=state_dim,
            output_dim=action_dim,
            net_arch=net_arch,
            activation_fn=activation_fn,
        )
        self.q_net = nn.Sequential(*q_net)

    def forward(self, x):
        """
        Predict the q-values.

        :param obs: Observation
        :return: The estimated Q-Value for each action.
        """
        return self.q_net(x)


if __name__ == "__main__":
    state_dim = 2
    action_dim = 5
    net = QNetwork(state_dim, action_dim)
    print(net)
    obs = torch.rand(1, state_dim)
    print(net(obs))
