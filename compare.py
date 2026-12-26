"""Train the five demos and evaluate them against the analytic solution."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import demo_continuous_soft_forward_pinn as soft
import demo_continuous_hard_forward_pinn as hard
import demo_discrete_forward_pinn as discrete
import demo_continuous_inverse_pinn as inverse
import demo_discrete_inverse_pinn as discrete_inverse


def main():
    torch.set_num_threads(1)
    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    t = torch.linspace(0, 1, 1001).reshape(-1, 1)
    cases = [
        ("Continuous soft", soft, 1),
        ("Continuous hard", hard, 1),
        ("Discrete forward", discrete, 1),
        ("Continuous inverse", inverse, 2),
        ("Discrete inverse", discrete_inverse, 2),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for column, rate in enumerate((1, 2)):
        curve, error = axes[:, column]
        curve.plot(t, torch.exp(-rate * t), color="black", lw=3, label="Exact")
        curve.set_title("Forward · λ = 1" if rate == 1 else "Inverse · λ = 2")
        curve.set_ylabel("u(t)")
        error.set_ylabel("Absolute error")
        error.set_xlabel("Time t")
        for axis in (curve, error):
            axis.grid(alpha=0.2)
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    rows = []
    for name, demo, rate in cases:
        print(name)
        model = demo.train()
        with torch.no_grad():
            prediction = model(t)
            difference = (prediction - torch.exp(-rate * t)).abs()
            estimate = model.lam.item() if rate == 2 else rate
            assert torch.isfinite(difference).all() and difference.max() < 0.05
            if demo is hard:
                assert prediction[0].item() == 1
            if rate == 2:
                assert abs(estimate - rate) < 0.1
            rows.append({
                "method": name,
                "rmse": difference.square().mean().sqrt().item(),
                "max_abs_error": difference.max().item(),
                "initial_abs_error": difference[0].item(),
                "lambda": estimate,
                "lambda_abs_error": abs(estimate - rate) if rate == 2 else "",
            })
        curve, error = axes[:, rate - 1]
        color = ["#00786f", "#8555b4", "#dc641a"][len(curve.lines) - 1]
        curve.plot(t, prediction, color=color, linestyle="--", label=name)
        error.plot(t, difference, color=color, label=name)
    for axis in axes.flat:
        axis.legend(fontsize=8)
    fig.savefig(results / "comparison.png", dpi=160)
    plt.close(fig)
    with (results / "metrics.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
