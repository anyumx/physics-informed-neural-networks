"""Continuous inverse problem for u' + lambda*u = 0 with u(0) = 1.

Learn lambda from synthetic observations at 20 times.
"""

import torch

import torch.nn as nn


class InversePINN(nn.Module):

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

    model = InversePINN()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Generate noiseless observations from the exact solution with lambda = 2.
    t_data = torch.linspace(0, 1, 20).reshape(-1, 1)
    u_data = torch.exp(-2 * t_data)

    for epoch in range(3000):
        # Resample collocation points in [0, 1] for each update.
        t = torch.rand(100, 1)

        t.requires_grad_(True)

        u = model(t)

        # Keep the derivative in the graph so the residual can train the network.
        u_t = torch.autograd.grad(
            u, t, grad_outputs=torch.ones_like(u), create_graph=True
        )[0]

        loss_ode = torch.mean((u_t + model.lam * u) ** 2)

        u_pred_data = model(t_data)
        loss_data = torch.mean((u_pred_data - u_data) ** 2)

        # Penalize deviations from the initial value.
        t0 = torch.zeros(1, 1)
        loss_ic = (model(t0) - 1) ** 2

        loss = loss_ode + loss_data + loss_ic

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        if epoch % 300 == 0:
            print(
                f"epoch={epoch:4d} "
                f"total={loss.item():.6f} "
                f"ode={loss_ode.item():.6f} "
                f"data={loss_data.item():.6f} "
                f"ic={loss_ic.item():.6f} "
                f"lambda={model.lam.item():.6f}"
            )

    return model


if __name__ == "__main__":
    model = train()

    test_t = torch.tensor([[0.5]])

    pred = model(test_t).item()

    exact = torch.exp(-2 * test_t).item()

    print("Learned lambda =", model.lam.item())
    print("True lambda =", 2.0)
    print("Predicted u(0.5) =", pred)
    print("Exact u(0.5) =", exact)
