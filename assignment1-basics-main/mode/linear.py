import torch
import einops
from torch import nn


class Linear(torch.nn.Module):

    def __init__(self, in_feature:int,out_feature:int,device:torch.device|None=None,dtype:torch.dtype|None=None):
        super.__init__()
        self.weight=nn.init.trunc_normal_(
            nn.Parameter(torch.rand(out_feature,in_feature)),
            mean=0,
            std=torch.sqrt(2/(in_feature+out_feature)),
            a=-3*torch.sqrt(2/(in_feature+out_feature)),
            b=3*torch.sqrt(2/(in_feature+out_feature))
            )

    def forwad(self,x:torch.tensor)->torch.tensor:

        return einops.einsum(x,self.weight,
                             "out in,... in ->... out")