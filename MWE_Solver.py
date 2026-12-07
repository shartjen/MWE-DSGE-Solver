import torch
import numpy as np
import matplotlib.pyplot as plt
from MWE_PolicyNetwork import PolicyNetwork

# Solver solves the model
class MWE_CSolver():
    def __init__(self, batch_size, do_debug=False):

        self.do_debug = do_debug         # debug mode
        # set model parameters
        self.alpha=0.5
        self.beta=0.95
        self.delta=0.1
        self.sigma=1
        self.k_star = 10.73  # Steady-state capital

        # Set other parameters
        self.range_width = 7            # Range width around steady state
        self.batch_size = batch_size    # batch_size for losses
        self.draw_interval = 50         # plotting each interval episodes

        # Initialize policy network
        self.policy_c = PolicyNetwork(do_debug=do_debug)

    # Production function
    def production(self, k):
        return k ** self.alpha

    # plot policy
    def plot_policy(self, num_points=200):
    
        # Generate input values in the range [k* - range_width, k* + range_width]
        k_values = torch.linspace(self.k_star - self.range_width, self.k_star + self.range_width, num_points).unsqueeze(1)
        
        # Evaluate the policy network on these input values
        with torch.no_grad():  # Disable gradient computation
            policy_values = self.policy_c(k_values)
        
        # Plot the policy function
        plt.figure(figsize=(8, 6))
        plt.plot(k_values.numpy(), policy_values.numpy(), label="Policy Function", color="blue")
        plt.axvline(x=self.k_star, color="red", linestyle="--", label="Steady State $k^*$")
        plt.title("Policy Function")
        plt.xlabel("$k_t$ (Capital)")
        plt.ylabel("Policy Output ($c_t$)")
        plt.legend()
        plt.grid()
        plt.show()

    # plot losses
    def plot_loss(self, losses):
        nplosses = np.array(losses)
        plt.plot(np.log10(nplosses))
        plt.title('Loss Curve During Training')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.show()
            
    def boundc(self, raw_ct, kt):
        upper_bound = (1 - self.delta) * kt + self.production(kt)
        lower_bound = torch.zeros_like(upper_bound) + 0.1  # Ensure no negative values for ct
                
        # First clamp to lower_bound (ct must be at least 0.1)
        ct = torch.max(lower_bound, raw_ct)
        
        # Then clamp to upper_bound (ct must not exceed upper_bound)
        # ct = torch.min(ct, upper_bound)

        return ct

    def loss_fn(self):
        krand = torch.rand(self.batch_size, 1, dtype=torch.float32, requires_grad=False)
        kt = self.k_star + 2 * self.range_width * (krand - 0.5)
        kt, _ = torch.sort(kt, dim=0)

        do_bound = False

        raw_ct = self.policy_c(kt)
        if self.do_debug:
            print("raw_ct:  ", raw_ct.squeeze())
        if do_bound:
            ct = self.boundc(raw_ct, kt)
        else:
            ct = raw_ct

        kt1 = (1 - self.delta) * kt + self.production(kt) - ct

        if self.do_debug:
            print("kt:  ", kt.squeeze(),
                  "\nct:  ", ct.squeeze(),
                  "\nkt1: ", kt1.squeeze())

        with torch.no_grad():
            raw_ct1 = self.policy_c(kt1)
        if do_bound:
            ct1 = self.boundc(raw_ct1, kt1)
        else:
            ct1 = raw_ct1

        if self.do_debug:
            print("ct1 data: ", ct1.squeeze())

        rt1 = self.alpha * (kt ** (self.alpha - 1))
        residual = ct1 - self.beta * (ct * (1 + rt1 - self.delta))

        if self.do_debug:
            print("ct1:  ", ct1.squeeze())
            print("rt1:  ", rt1.squeeze(),
                  "\nresidual: ", residual.squeeze())

        loss = torch.abs((residual ** 2)).mean()
        return loss
