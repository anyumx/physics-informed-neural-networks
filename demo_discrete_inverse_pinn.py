"""Discrete inverse problem for u' + lambda*u = 0 with u(0) = 1.

Learn lambda from synthetic observations at 20 times.
"""

import torch
import torch.nn as nn


class DiscreteInverseNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Map scalar time to a scalar output through two tanh layers.
        self.net = nn.Sequential(
            nn.Linear(1, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

        # Optimize the decay rate alongside the network weights.
        self.lam = nn.Parameter(torch.tensor([0.5]))

    def forward(self, t):
        return self.net(t)


def train():
    torch.manual_seed(0)

    model = DiscreteInverseNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    num_steps = 50
    t_grid = torch.linspace(0, 1, num_steps + 1).reshape(-1, 1)
    dt = 1 / num_steps

    # Generate noiseless observations from the exact solution with lambda = 2.
    t_data = torch.linspace(0, 1, 20).reshape(-1, 1)
    u_data = torch.exp(-2 * t_data)

    for epoch in range(4000):
        t_now = t_grid[:-1]
        t_next = t_grid[1:]

        u_now = model(t_now)
        u_next = model(t_next)

        # Evaluate the forward difference and the decay term at the left endpoint.
        residual = (u_next - u_now) / dt + model.lam * u_now
        loss_equation = torch.mean(residual ** 2)

        loss_data = torch.mean((model(t_data) - u_data) ** 2)

        # Penalize deviations from the initial value.
        loss_initial = (model(torch.zeros(1, 1)) - 1) ** 2

        loss = loss_equation + loss_data + loss_initial

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 400 == 0:
            print(
                f"epoch={epoch:4d} "
                f"loss={loss.item():.6f} "
                f"equation={loss_equation.item():.6f} "
                f"data={loss_data.item():.6f} "
                f"initial={loss_initial.item():.6f} "
                f"lambda={model.lam.item():.6f}"
            )

    return model


if __name__ == "__main__":
    model = train()

    t_test = torch.tensor([[0.5]])
    u_pred = model(t_test).item()
    u_true = torch.exp(-2 * t_test).item()

    print("Learned lambda =", model.lam.item())
    print("True lambda =", 2.0)
    print("Predicted u(0.5) =", u_pred)
    print("Exact u(0.5) =", u_true)

