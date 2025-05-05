import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """ A residual block that applies a linear transformation followed by ReLU and dropout. """
    def __init__(self, input_dim, output_dim):
        super(ResidualBlock, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.linear2 = nn.Linear(output_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        out = self.relu(self.linear(x))
        out = out + identity  # Add the input x to the output of linear layer
        return out

class ModelWithResiduals(nn.Module):
    """ A neural network model with an initial layer, residual blocks, and a final output layer. """
    def __init__(self, input_dim, hidden_layer_size, output_dim, num_blocks=9):
        #debug 
        print(f"Input dimension: {input_dim}")
        print(f"Output dimension: {output_dim}")
        print(f"Hidden layer size: {hidden_layer_size}")
        print(f"Number of blocks: {num_blocks}")

        super(ModelWithResiduals, self).__init__()
        self.initial_layer = nn.Linear(input_dim, hidden_layer_size)
        self.relu = nn.ReLU()
        
        # Create a list of residual blocks
        residual_blocks = []
        for _ in range(num_blocks):
            residual_blocks.append(ResidualBlock(hidden_layer_size, hidden_layer_size))
        
        self.residual_blocks = nn.Sequential(*residual_blocks)
        self.final_layer = nn.Linear(hidden_layer_size, output_dim)

    def forward(self, x):
        x = self.relu(self.initial_layer(x))
        x = self.residual_blocks(x)
        x = self.final_layer(x)
        return x 