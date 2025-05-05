import torch
import torch.nn as nn

class FullyConnectedBlock(nn.Module):
    """A fully connected block that applies a linear transformation followed by ReLU and dropout."""
    def __init__(self, input_dim, output_dim):
        super(FullyConnectedBlock, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.relu(self.linear(x))
        return out

class ModelWithFullyConnected(nn.Module):
    """A neural network model with an initial layer, multiple fully connected blocks, and a final output layer."""
    def __init__(self, input_dim, hidden_layer_size, output_dim, num_blocks=10):
        super(ModelWithFullyConnected, self).__init__()
        self.initial_layer = nn.Linear(input_dim, hidden_layer_size)
        self.relu = nn.ReLU()
        
        # Create a list of fully connected blocks
        fc_blocks = []
        for _ in range(num_blocks):
            fc_blocks.append(FullyConnectedBlock(hidden_layer_size, hidden_layer_size))
        
        self.fully_connected_blocks = nn.Sequential(*fc_blocks)
        self.final_layer = nn.Linear(hidden_layer_size, output_dim)

    def forward(self, x):
        x = self.relu(self.initial_layer(x))
        x = self.fully_connected_blocks(x)
        x = self.final_layer(x)
        return x 