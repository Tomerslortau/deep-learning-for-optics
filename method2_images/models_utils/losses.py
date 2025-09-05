import torch
from torch import nn
import torch.nn.functional as F

"""

Defines a custom L1 loss that optionally destandardizes predictions and targets using stored dataset statistics.
Allows application of L1 loss on a subset of output coordinates (e.g., fault-specific indices).

"""
class NonStandardizedSubsetL1Loss(nn.Module):
    def __init__(self,fault_indicies=None,y_stats=None,main_device='cpu',reduction='mean'):
        """
            fault_indicies: A tuple or a list of fault indicies or a boolean mask to select fault elements.
            y_stats:        An optional dictionary containing the mean and std of the y values for destandarization.
                            If the dictionary is None then no destrandization is applied.
            main_device:    Device to be used for the L1 Loss calculation
            reduction:      'mean', 'std' or 'none'

            NOTE:           In y_stats is not None, input tensors of forward(*,*,ds_type) are considered to have
                            the same shape of y_stats[ds_type]['mean'] and y_stats[ds_type]['std']
        """
        super().__init__()
        self.fault_indicies = fault_indicies
        self.y_stats = {k1:{k2:torch.from_numpy(v2).to(main_device) for (k2,v2) in v1.items()} for (k1,v1) in y_stats.items()}
        self.reduction = reduction
    
    def _destandardize(self, y, ds_type):
        assert ds_type in self.y_stats.keys()
        mean = self.y_stats[ds_type]['mean']
        std = self.y_stats[ds_type]['std']
        return y * std + mean

    def forward(self, y_input, y_target, ds_type):
        if self.y_stats is not None:
            y_input = self._destandardize(y_input, ds_type)
            y_target = self._destandardize(y_target, ds_type)
        if self.fault_indicies is None:
            return F.l1_loss(y_input, y_target, reduction=self.reduction)
        # Apply Subset selection
        y_input_subset = y_input[:,:,self.fault_indicies]
        y_target_subset = y_target[:,:,self.fault_indicies]
        return F.l1_loss(y_input_subset, y_target_subset, reduction=self.reduction)
