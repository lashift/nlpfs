import torch 
from torch import nn
from einops import rearrange,einsum

class RMS(nn.Module):
    def __init__(self, d_model:int,eps:float=1e-5,
                device=None,dtype=None):
        super().__init__()
        self.weigts=nn.Parameter(torch.ones(d_model))
        self.eps=eps
        self.d_model=d_model

    def forward(self,x:torch.Tensor)->torch.Tensor:
        in_type=x.dtype
        x=x.to(torch.float32)

        y=(x**2).sum(dim=-1)

        y=torch.sqrt(y/self.d_model+self.eps)

        y=rearrange(y,"... -> ... 1")

        x=x/y

        return einsum(x,self.weigts,
                      "... d,d->... d").to(in_type)




