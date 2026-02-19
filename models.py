import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        layers = []
        in_dim = config["obs_dim"]
        for h in config["hidden_sizes"]:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        layers.append(nn.Linear(in_dim, config["act_dim"]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPValue(nn.Module):
    def __init__(self, config):
        super().__init__()
        layers = []
        in_dim = config["obs_dim"]
        for h in config["hidden_sizes"]:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.Tanh())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
