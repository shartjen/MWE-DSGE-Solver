# solver.py

import math
import numpy as np
import torch
import torch.optim as optim
from MWE_Solver import MWE_CSolver

DO_DEBUG = False

# Define the main function
def main(epochs=100, batch_size=100, learning_rate=0.001, grad_clip_value=1):
    
    print("Epochs Total: ", epochs)
    print("Learning Rate: ", learning_rate)
    print("Batch Size: ", batch_size)
    print("Clipping Value: ", grad_clip_value)
    
    # Init  Solver
    solver = MWE_CSolver(batch_size, do_debug=DO_DEBUG)

    # Adam optimizer
    optimizer = optim.Adam(solver.policy_c.parameters(), lr=learning_rate)

    # List to store all losses
    losses = []

    # Training loop
    for epoch in range(epochs):
        optimizer.zero_grad()  # Zero the gradients

        # Compute loss
        loss = solver.loss_fn()

        print("Loss:", loss.squeeze())

        # Backpropagation
        loss.backward()

        if solver.do_debug:
            for name, param in solver.policy_c.named_parameters():
                if param.grad is not None:
                    print(f"{name} gradients: {param.grad.flatten()[:50]}")

        # # Gradient clipping
        torch.nn.utils.clip_grad_norm_(solver.policy_c.parameters(), max_norm=grad_clip_value)

        # Update parameters using Adam
        optimizer.step()

        # Append loss to the list
        losses.append(loss.item())

        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Log10 Loss: {math.log10(loss.item())}")
            solver.plot_loss(losses)
            solver.plot_policy()
            
    solver.plot_loss(losses)
    solver.plot_policy()

if __name__ == "__main__":
    # Call main with default parameters or pass different ones as needed
    main(epochs=2000, batch_size=256, learning_rate=0.001, grad_clip_value=0.1)
