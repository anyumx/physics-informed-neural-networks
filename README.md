# Physics-Informed Neural Networks: A Comparative Study of Forward and Inverse Problems

Five PyTorch examples explore how the treatment of time and initial conditions affects learning an exponential decay curve. These educational ordinary differential equation (ODE) demos are separate from research on electric motor modeling and domain decomposition.

## Problem

For $0 \le t \le 1$, solve

$$
u'(t) + \lambda u(t) = 0, \qquad u(0)=1, \qquad u(t)=e^{-\lambda t}.
$$

In the forward problem, the decay rate is fixed at 1. In the inverse problem, the network learns both the curve and the rate from 20 equally spaced, noiseless observations of $e^{-2t}$, including both endpoints. The trainable rate starts at 0.5.

## Run locally

Tested on macOS with Python 3.9.6 and CPU PyTorch. From the extracted project directory, use a Python 3.9–3.12 environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python compare.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The comparison trains all five models, checks the predictions and rewrites the [metrics](results/metrics.csv) and [figure](results/comparison.png). Run any demo individually with `python demo_continuous_hard_forward_pinn.py` or substitute another filename below. Each prints the prediction and exact value at $t=0.5$.

## Methods

Every model uses two 16-unit hidden layers with tanh activations and a scalar output. Each run resets the PyTorch seed to 0 and uses Adam with learning rate 0.01. The comparison uses one CPU thread.

| Script | Residual | Initial condition | Updates |
| --- | --- | --- | ---: |
| [Continuous soft forward](demo_continuous_soft_forward_pinn.py) | Autograd | Penalty | 2,000 |
| [Continuous hard forward](demo_continuous_hard_forward_pinn.py) | Autograd | Output transform | 2,000 |
| [Discrete forward](demo_discrete_forward_pinn.py) | Forward difference | Penalty | 3,000 |
| [Continuous inverse](demo_continuous_inverse_pinn.py) | Autograd | Penalty | 3,000 |
| [Discrete inverse](demo_discrete_inverse_pinn.py) | Forward difference | Penalty | 4,000 |

Continuous models resample 100 uniform times per update and use automatic differentiation to compute $r=\hat u'(t)+\lambda\hat u(t)$. Discrete models use 50 equal intervals of length $h=0.02$ and minimize the residual

$$
r_n = \frac{\hat u(t_{n+1})-\hat u(t_n)}{h}+\lambda\hat u(t_n).
$$

The loss starts with the mean squared residual. Soft constraints add $(\hat u(0)-1)^2$. The hard model uses $\hat u(t)=1+tN_\theta(t)$, which enforces the initial value for every choice of network weights. Both inverse models also add the mean squared observation error. All terms have unit weight.

## Results

![Predicted and exact curves above absolute errors for the forward and inverse problems](results/comparison.png)

The table reports a single run on 1,001 equally spaced evaluation times including the endpoints. RMSE is the square root of the mean squared difference from the analytic curve. The evaluation grid includes training locations. The checks require finite predictions, maximum absolute error below 0.05, exact hard enforcement at zero and inverse rate error below 0.1.

| Model | RMSE | Max absolute error | Absolute error at zero | Learned rate |
| --- | ---: | ---: | ---: | ---: |
| Continuous soft forward | 0.010478 | 0.010942 | 0.009356 | — |
| Continuous hard forward | 0.000083 | 0.000138 | 0 | — |
| Discrete forward | 0.002861 | 0.003719 | 0.000002 | — |
| Continuous inverse | 0.005405 | 0.005717 | 0.004302 | 1.996013 |
| Discrete inverse | 0.000102 | 0.000167 | 0.000016 | 1.960373 |

The discrete inverse model fits the curve closely while underestimating the rate. Substituting the exact curve into the discrete residual gives a zero residual at $(1-e^{-2h})/h \approx 1.96053$. This explains why the fitted rate is close to 1.96037. The continuous inverse model recovers the true rate more closely. The training budgets differ, and the results describe one seed.

## Provenance and publication

The project draws on six supplied Python demos and the accompanying PINN notes. The original continuous forward example and the explicit soft-constraint example use the same training method. The latter covers both. The comparison script, figure and metrics were added for this project.

Before publishing, confirm ownership and permission to share the code and material derived from the notes. Check any internship, lab or collaborator agreements, credit borrowed code and tutorials, and retain applicable license notices. Choose a repository license only after confirming the rights to do so.
