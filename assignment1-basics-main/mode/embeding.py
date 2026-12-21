import torch
from torch import nn
import torch.nn.functional as F
from einops import einsum

class Embeding(nn.Module):

    def __init__(self,num_embeding:int,embeding_dim:int,
                 device:torch.device|None=None,dtype:torch.dtype|None=None):
        super().__init__()
        self.weights=nn.init.trunc_normal_(
            nn.Parameter(torch.empty(num_embeding,embeding_dim)),
            mean=0,
            std=1,
            a=-3,
            b=3
        )

    def forward(self,token_ids:torch.Tensor)->torch.Tensor:
        one_hot_token_ids=F.one_hot(token_ids,num_classes=self.weights.shape[0]).float()
        return einsum(one_hot_token_ids,self.weights,
                      "... seq vocab, vocab dim -> ... seq dim")
