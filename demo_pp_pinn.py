"""Three-region PP-PINN for a normalized 1D magnetostatic problem."""
from pathlib import Path

import torch
from torch import nn


class Region(nn.Module):
    """One network for a layer with constant reluctivity and current density."""

    def __init__(self, name, left, right, reluctivity, current):
        super().__init__()
        self.name = name
        self.left = left
        self.right = right
        self.nu = reluctivity
        self.current = current
        self.net = nn.Sequential(
            nn.Linear(1, 16), nn.Tanh(),
            nn.Linear(16, 16), nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        # Normalize each layer independently. Autograd accounts for the scaling.
        local = (x - self.left) / (self.right - self.left)
        potential = self.net(2 * local - 1)
        # Enforce A(0) = A(1) = 0 at the outer boundaries.
        if self.left == 0:
            return local * potential
        if self.right == 1:
            return (1 - local) * potential
        return potential


def derivative(value, x):
    return torch.autograd.grad(value.sum(), x, create_graph=True)[0]


def interface_jumps(left, right):
    # With no sheet current, both A and nu*dA/dx are continuous.
    x = torch.tensor([[left.right]], requires_grad=True)
    a_left, a_right = left(x), right(x)
    flux_left = left.nu * derivative(a_left, x)
    flux_right = right.nu * derivative(a_right, x)
    return a_left - a_right, flux_left - flux_right


def train():
    torch.manual_seed(0)
    regions = nn.ModuleList([
        Region("Rotor", 0.0, 0.4, 1.0, 0.0),
        Region("Air gap", 0.4, 0.6, 4.0, 0.0),
        Region("Stator", 0.6, 1.0, 1.0, 1.0),
    ])
    grids = [torch.linspace(r.left, r.right, 34)[1:-1, None] for r in regions]

    def loss():
        pde = 0
        for region, grid in zip(regions, grids):
            x = grid.detach().requires_grad_(True)
            slope = derivative(region(x), x)
            residual = -region.nu * derivative(slope, x) - region.current
            pde = pde + residual.square().mean()

        interface = 0
        for left, right in zip(regions, regions[1:]):
            jump_a, jump_flux = interface_jumps(left, right)
            interface = interface + jump_a.square().mean() + jump_flux.square().mean()
        return pde + 10 * interface

    optimizer = torch.optim.Adam(regions.parameters(), lr=0.005)
    for epoch in range(1000):
        optimizer.zero_grad()
        total = loss()
        total.backward()
        optimizer.step()
        if epoch % 250 == 0:
            print(f"Adam {epoch:4d}  loss={total.item():.3e}")

    # Refine the joint solution on the same fixed collocation points.
    optimizer = torch.optim.LBFGS(
        regions.parameters(), max_iter=400, line_search_fn="strong_wolfe",
        tolerance_change=1e-13,
    )

    def closure():
        optimizer.zero_grad()
        total = loss()
        total.backward()
        return total

    optimizer.step(closure)
    print(f"Final loss = {loss().item():.3e}")
    return regions


def exact(x, nu):
    # Integrate nu*A' = C - max(x - 0.6, 0), then impose A(1) = 0.
    c = 0.08 / 0.85
    distance = x - 0.75 * (x - 0.4).clamp(0, 0.2)
    stator_x = (x - 0.6).clamp_min(0)
    a = c * distance - 0.5 * stator_x.square()
    b = (stator_x - c) / nu
    return a, b


def evaluate(regions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    errors = [[], []]
    for region in regions:
        x = torch.linspace(region.left, region.right, 201)[:, None].requires_grad_(True)
        a = region(x)
        # For A = (0, 0, A_z(x)), the magnetic flux density is B_y = -dA_z/dx.
        b = -derivative(a, x)
        for axis, values, reference, parts in zip(axes, (a, b), exact(x, region.nu), errors):
            parts.append((values - reference).detach())
            labels = ("Exact", "PP-PINN") if region.left == 0 else (None, None)
            axis.plot(x.detach(), reference.detach(), color="black", lw=2, label=labels[0])
            axis.plot(x.detach(), values.detach(), "--", color="#008678", label=labels[1])
            axis.axvspan(region.left, region.right, color="#77a8d6",
                         alpha=0.18 if region.name == "Air gap" else 0.05)
        axes[0].text((region.left + region.right) / 2, 1.02, region.name,
                     transform=axes[0].get_xaxis_transform(), ha="center")
    axes[0].set_ylabel("Potential A_z")
    axes[1].set_ylabel("Flux density B_y")
    axes[1].set_xlabel("Normalized position x")
    for axis in axes:
        axis.legend(loc="upper left")
        axis.grid(alpha=0.2)
    output = Path(__file__).parent / "results"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "pp_pinn.png", dpi=180)
    plt.close(fig)

    for name, parts in zip(("A_z", "B_y"), errors):
        error = torch.cat(parts)
        print(f"{name} RMSE = {error.square().mean().sqrt().item():.3e}")
        print(f"{name} max error = {error.abs().max().item():.3e}")
    for left, right in zip(regions, regions[1:]):
        da, dq = interface_jumps(left, right)
        print(f"x={left.right}: |jump A|={abs(da.item()):.3e}, "
              f"|jump nu*A'|={abs(dq.item()):.3e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    evaluate(train())
