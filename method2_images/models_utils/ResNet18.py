# create model for simple ResNet18
import torch
import torch.nn as nn
import torchvision.models as models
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

class ResNet18(nn.Module):
    def __init__(self, mid_image_shape, num_images, output_shape, main_device=None):
        # assumes the middle image shape is the largest with respect to both height and width
        # assumes odd number of images
        self.output_shape = output_shape
        num_images = num_images
        output_size = output_shape[0] * output_shape[1]  # Assuming output_shape is [num_elements_x, DOF]
        super(ResNet18, self).__init__()
        # create upsample layer for each image which is not the central one, which is assumed to have the largest resolution
        if num_images > 1:
            self.upsamples = nn.ModuleList()
            for i in range(num_images - 1):
                self.upsamples.append(nn.Upsample(size=mid_image_shape, mode='bilinear', align_corners=False))
        # Load the pre-trained ResNet18 model
        self.resnet18 = models.resnet18(weights=None)
        # Replace the first convolutional layer to accept num_images-channel input (grayscale images)
        self.resnet18.conv1 = nn.Conv2d(num_images, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # Replace the batch normalization layers with group normalization
        replace_bn_with_gn(self.resnet18, num_groups=32)
        # Modify the final fully connected layer to match the number of classes
        self.resnet18.fc = nn.Sequential(nn.Dropout(p=0.5),nn.Linear(self.resnet18.fc.in_features, output_size))
        # Move the model to the specified main_device if provided
        if main_device is not None:
            for i in range(num_images - 1):
                self.upsamples[i].to(main_device)
            self.resnet18.to(main_device)

    def forward(self, x):
        batch_size = x[0].shape[0]
        upImages = []
        for i in range(len(x) // 2):
            upImages.append(self.upsamples[i](x[i]))
        upImages.append(x[len(x) // 2])
        for i in range(len(x) // 2 + 1, len(x)):
            upImages.append(self.upsamples[i-1](x[i]))
        images_channels = torch.cat(upImages, dim=1)  # Concatenate the upsampled images along the channel dimension
        return self.resnet18(images_channels).reshape(batch_size, self.output_shape[0], self.output_shape[1])  # Forward pass through the modified ResNet18
