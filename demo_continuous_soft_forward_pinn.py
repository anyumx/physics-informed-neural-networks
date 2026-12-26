"""Continuous forward problem for u' + lambda*u = 0 with u(0) = 1.

Solve for u(t) with lambda fixed at 1.
"""

import torch
import torch.nn as nn


class Net(nn.Module):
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

    def forward(self, t):
        return self.net(t)


def train():
    torch.manual_seed(0)

    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(2000):
        # Resample collocation points in [0, 1] for each update.
        t = torch.rand(100, 1)
        t.requires_grad_(True)

        u = model(t)

        # Keep the derivative in the graph so the residual can train the network.
        u_t = torch.autograd.grad(
            u, t, grad_outputs=torch.ones_like(u), create_graph=True
        )[0]

        loss_equation = torch.mean((u_t + u) ** 2)

        # Penalize deviations from the initial value.
        t0 = torch.zeros(1, 1)
        # Penalize deviations from the initial value.
        loss_initial = (model(t0) - 1) ** 2

        loss = loss_equation + loss_initial

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(
                f"epoch={epoch:4d} "
                f"loss={loss.item():.6f} "
                f"equation={loss_equation.item():.6f} "
                f"initial={loss_initial.item():.6f}"
            )

    return model


if __name__ == "__main__":
    model = train()

    t_test = torch.tensor([[0.5]])
    u_pred = model(t_test).item()
    u_true = torch.exp(-t_test).item()

    print("Predicted u(0.5) =", u_pred)
    print("Exact u(0.5) =", u_true)

