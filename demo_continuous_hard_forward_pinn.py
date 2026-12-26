"""Continuous forward problem for u' + lambda*u = 0 with u(0) = 1.

Solve for u(t) with lambda fixed at 1.
"""

import torch
import torch.nn as nn


class HardConstraintNet(nn.Module):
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
        # Multiplying by t forces the correction to vanish at t = 0.
        raw_output = self.net(t)
        return 1 + t * raw_output


def train():
    torch.manual_seed(0)

    model = HardConstraintNet()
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

        loss = torch.mean((u_t + u) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            u0 = model(torch.zeros(1, 1)).item()
            print(f"epoch={epoch:4d} loss={loss.item():.6f} u(0)={u0:.6f}")

    return model


if __name__ == "__main__":
    model = train()

    t_test = torch.tensor([[0.5]])
    u_pred = model(t_test).item()
    u_true = torch.exp(-t_test).item()

    print("Predicted u(0.5) =", u_pred)
    print("Exact u(0.5) =", u_true)
    print("Check u(0) =", model(torch.zeros(1, 1)).item())

