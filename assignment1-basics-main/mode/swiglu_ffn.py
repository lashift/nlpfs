import torch
from torch import nn
from einops import rearrange,einsum
import math

class SwiGlu_ffn(nn.Module):

    def __init__(self,d_model:int,d_ffn:int,device,dtype ):
        super().__init__()
        std=math.sqrt(2/(d_model+d_ffn))
        self.w1=nn.init.trunc_normal_(
            nn.Parameter(torch.empty(d_ffn,d_model)),
            mean=0,
            std=std,
            a=-3*std,
            b=3*std
        )
        self.w2=nn.init.trunc_normal_(
                    nn.Parameter(torch.empty(d_model,d_ffn)),
                    mean=0,
                    std=std,
                    a=-3*std,
                    b=3*std
                )
        self.w3=nn.init.trunc_normal_(
                    nn.Parameter(torch.empty(d_ffn,d_model)),
                    mean=0,
                    std=std,
                    a=-3*std,
                    b=3*std
                )

    def silu(self,x:torch.Tensor)->torch.Tensor:
        return x*nn.Sigmoid()(x)

    def forward(self,x:torch.Tensor)->torch.Tensor:
        w1x=einsum(x,self.w1,
                   "... d,d_f d->... d_f")
        w2x=einsum(x,self.w3,
                   "... d,d_f d->... d_f")

        wx=self.silu(w1x)@w2x

        return einsum(wx,self.w2,
                      "... d_f,d d_f->... d")