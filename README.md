# PP-PINN for a three-layer magnetic field

This educational example adapts the rotor, air gap and stator partition in the supplied PMSM notes to a normalized one-dimensional magnetostatic problem. The layer widths and material values are illustrative. The model covers a single static field profile. Torque, losses and efficiency maps require additional motor geometry and operating conditions.

## Run

Use the same environment as the PINN ODE demos, or install the dependencies in a Python virtual environment. Tested with Python 3.9.6 and CPU PyTorch 2.8.0.

```bash
python -m pip install -r requirements.txt
python demo_pp_pinn.py
```

The script trains three networks, prints errors and saves the plot below.

![Magnetic potential and flux density compared with the exact solution](results/pp_pinn.png)

## Model

Each layer has a separate neural network with two 16-unit tanh layers. Each predicts the axial magnetic vector potential $A=A_z(x)$. The transverse flux density is $B_y=-A'(x)$.

| Layer | Interval | Reluctivity $\nu$ | Current density $J_z$ |
| --- | --- | ---: | ---: |
| Rotor | 0 to 0.4 | 1 | 0 |
| Air gap | 0.4 to 0.6 | 4 | 0 |
| Stator | 0.6 to 1 | 1 | 1 |

The outer networks enforce $A(0)=A(1)=0$ by construction. Each layer contributes the mean squared residual of $-\nu A''=J_z$ at 32 interior points. At each interface, the loss adds ten times the sum of squared jumps in $A$ and $\nu A'$. The latter equals $-H_y$ and is continuous in the absence of sheet current. The air gap has higher reluctivity, so the slope of $A$ and the value of $B_y$ can jump.

Training uses seed 0, 1,000 Adam steps and up to 400 L-BFGS iterations. The exact solution is used only for evaluation. Integrating the equation gives $\nu A'=C-\max(x-0.6,0)$. The outer conditions give $C=0.08/0.85$.

## Results

The evaluation uses 201 points per layer, including both one-sided values at each interface. See the [run log](results/metrics.txt) for RMSE, maximum errors and interface jumps.
