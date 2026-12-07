import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

do_debug = False

def hidden_init(layer):
    fan_in = layer.weight.data.size()[0]
    # multiplying by 0.3 to make the policy start with values around half the input, so policy ~= 0.5*kt
    lim = 0.2 / np.sqrt(fan_in)
    return (0, lim)

# Neural Network for policy functions
class PolicyNetwork(nn.Module):
    def __init__(self, do_debug=False):
        super(PolicyNetwork, self).__init__()
 
        self.do_debug = do_debug  
        self.do_resid = False
        lsize = [64,64]         
        # lsize = [128,96,64,32]         
        #lsize = [96,64,32,24]         
        # lsize = [256,196,128, 96]         
        self.input_layer = nn.Linear(1, lsize[0])
        self.fc1 = nn.Linear(lsize[0], lsize[1])
        # self.fc2 = nn.Linear(lsize[1], lsize[2])
        # self.fc3 = nn.Linear(lsize[2], lsize[3])
        if self.do_resid:
            self.resid = nn.Linear(lsize[0], lsize[1])  # projection from input to final
        self.output_layer = nn.Linear(lsize[1], 1)
        
        self.reset_parameters()

        # Convert model parameters to float64 (double precision)
        for param in self.parameters():
            param.data = param.data.to(torch.float32)  # Ensure model parameters are in float64
   
    def forward(self, x):
        x0 = F.softplus(self.input_layer(x))
        x1 = F.softplus(self.fc1(x0))
        # x2 = F.softplus(self.fc2(x1))
        # x3 = F.softplus(self.fc3(x2))
        if self.do_resid:
            x1 = x1 + self.resid(x0)
        x2 = F.softplus(self.output_layer(x1))
        return x2

    def reset_parameters(self):
        self.input_layer.weight.data.uniform_(*hidden_init(self.input_layer))
        self.fc1.weight.data.uniform_(*hidden_init(self.fc1))
        # self.fc2.weight.data.uniform_(*hidden_init(self.fc2))
        # self.fc3.weight.data.uniform_(*hidden_init(self.fc3))
        if self.do_resid:
            self.resid.weight.data.uniform_(*hidden_init(self.resid))
        self.output_layer.weight.data.uniform_(*hidden_init(self.output_layer))

        if self.do_debug:
            # Debug: Print initial weights
            print(f"Input Layer Weights: {self.input_layer.weight.data[:].squeeze()}")
            print(f"FC1 Layer Weights: {self.fc1.weight.data[:].flatten()[:50]}")
            # print(f"FC2 Layer Weights: {self.fc2.weight.data[:].squeeze()}")
            print(f"Output Layer Weights: {self.output_layer.weight.data[:].squeeze()}")
