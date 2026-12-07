# Nonlinear DSGE Solver (MWE)

A Minimum Working Example (MWE) in Python for computing global, nonlinear numerical solutions to a deterministic Dynamic Stochastic General Equilibrium (DSGE) model using deep learning.

## Overview
This solver approximates the solution to the Euler Euqation with the optimal consumption/policy function over the continous capital state space, using a PyTorch neural network (`PolicyNetwork`). Network weights are trained via Adam/SGD by minimizing the Mean Squared Error (MSE) residuals of the consumption Euler equation.

## Project Structure
* `MWE_PolicyNetwork.py` — Multi-layer neural network architecture approximating the policy function.
* `MWE_Solver.py` — Economic parameters, capital transition mechanics, Euler residual loss function, and plotting utilities.
* `MWE_run_solver.py` — Main training loop and hyperparameter configuration.
* `*.ipynb` — Interactive Jupyter notebook for running and visualizing experiments.

## Quickstart
```bash
pip install -r requirements.txt
python -c "from MWE_run_solver import main; main(epochs=250, batch_size=512, learning_rate=0.001, grad_clip_value=1)"
```