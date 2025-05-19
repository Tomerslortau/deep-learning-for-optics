import torch
import torch.nn as nn
from torchvision.models import resnet18

"""

Defines the main model architecture:
- A multi-branch ResNet18 backbone (one per image)
- Lightweight MLPs for associated metadata
- Embedding concatenation followed by a residual MLP with GELU activation

"""

class ResidualMLP(nn.Module):
    def __init__(self,dim,dropout_p=0.05):
        super(ResidualMLP, self).__init__()
        self.fc1 = nn.Linear(dim,dim)
        self.fc2 = nn.Linear(dim,dim)
        self.dropout = nn.Dropout(p=dropout_p)
        self.activation = nn.GELU()
    def forward(self, x):
        residual = x
        x = self.activation(self.fc1(x))
        x = self.fc2(x)
        x  = x + residual
        x = self.dropout(x)
        return x

def replace_bn_with_gn(model, num_groups=32):
    """
    Recursively replaces all BatchNorm2d layers with GroupNorm layers.
    
    Args:
        model (nn.Module): The ResNet model.
        num_groups (int): Number of groups for GroupNorm.
    
    Returns:
        nn.Module: The modified model.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.BatchNorm2d):
            num_channels = module.num_features  # Get the number of channels
            setattr(model, name, nn.GroupNorm(num_groups=min(num_groups, num_channels), num_channels=num_channels))
        else:
            replace_bn_with_gn(module, num_groups)  # Recursively replace in submodules

    return model

class MultiResNet18_MLP(nn.Module):
    def __init__(self, num_images, metadata_size, output_shape, devices,kernel_size=7):
        super(MultiResNet18_MLP, self).__init__()
        self.num_images = num_images
        self.metadata_size = metadata_size
        self.devices = devices
        self.num_gpus = len(devices)
        self.resnets = nn.ModuleList()
        self.mlps = nn.ModuleList()
        self.output_shape = output_shape
        output_size = output_shape[0] * output_shape[1] # output_shape = [resolution_x, resolution_y]
        fc_in_features_num = 0
        for idx in range(self.num_images):
            gpu_idx = idx % self.num_gpus
            resnet = resnet18(weights=None)
            resnet = replace_bn_with_gn(resnet, num_groups=32)  # Convert BN to GN
            resnet.conv1 = nn.Conv2d(1,64, kernel_size=kernel_size, stride=1, padding=1, bias=False)
            resnet = nn.Sequential(*list(resnet.children())[:-1])
            resnet = resnet.to(devices[gpu_idx])
            self.resnets.append(resnet)
            fc_in_features_num += 512
            mlp = nn.Sequential(
                nn.Linear(metadata_size, 16),
                nn.ReLU(),
                nn.Linear(16, 32),
                nn.ReLU(),
                nn.Linear(32, 64),
            )
            mlp = mlp.to(devices[gpu_idx])
            self.mlps.append(mlp)
            fc_in_features_num += 64
        self.main_device = devices[0]
        self.ln = nn.LayerNorm(fc_in_features_num).to(self.main_device)
        self.resMLP1 = ResidualMLP(fc_in_features_num).to(self.main_device)
        self.fc_out = nn.Linear(fc_in_features_num, output_size).to(self.main_device)

    def forward(self, x):
        # assume len(x) != 0
        images, list_of_metadata = x
        assert len(images) == self.num_images
        batch_size = images[0].shape[0]
        states = []

        for idx in range(self.num_images):
            gpu_idx = idx % self.num_gpus
            image = images[idx].unsqueeze(1) # add channel dimension
            metadata = list_of_metadata[idx]
            if gpu_idx!=0:
                image = image.to(self.devices[gpu_idx], non_blocking=True)
                metadata = metadata.to(self.devices[gpu_idx], non_blocking=True)
            states.append(self.resnets[idx](image).view(batch_size, -1).to(self.main_device, non_blocking=True) / 100)
            states.append(self.mlps[idx](metadata).view(batch_size, -1).to(self.main_device, non_blocking=True))
        out = self.ln(torch.cat(states,dim=1))
        out = self.resMLP1(out)
        out = self.fc_out(nn.GELU()(out))
        out = out.reshape(batch_size,self.output_shape[0],self.output_shape[1])
        return out

