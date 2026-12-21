import torch
from torch import nn
from einops import repeat,rearrange,einsum,reduce,stack


class Rope(nn.Module):
    def __init__(self, theta:float,d_k:int,max_seq_len:int,device=None):
        super().__init__()
        exp_index=torch.tensor([(2*i-2)/d_k for i in range(d_k//2+1)[1:]])
        # exp_theta=repeat(theta**exp_index,'n -> len n',len=max_seq_len)
        # token_index=repeat(torch.tensor(range(max_seq_len)),'n -> n k',k=d_k//2)
        exp_theta=theta**exp_index
        token_index=torch.tensor(range(max_seq_len)).unsqueeze(-1)
        sin_rp=torch.sin(token_index/exp_theta)
        cos_rp=torch.cos(token_index/exp_theta)

        self.register_buffer('cos_rp',cos_rp,persistent=False)
        self.register_buffer('sin_rp',sin_rp,persistent=False)


    def forward(self,x:torch.Tensor,token_positions:torch.Tensor)->torch.Tensor:
        if token_positions.numel():
            sin_po=self.sin_rp[token_positions]
            cos_po=self.cos_rp[token_positions]
            if len(x.shape)-len(token_positions.shape)>1:
                sin_po=sin_po.unsqueeze(1)
                cos_po=cos_po.unsqueeze(1)
        else:
            sin_po=self.sin_rp[range(x.shape[-2])]
            cos_po=self.cos_rp[range(x.shape[-2])]

        x_split=rearrange(x,"... (d 2)->... 2 d")
        x_odd=cos_po*x_split[...,0,:]-sin_po*x_split[...,1,:]
        x_even=sin_po*x_split[...,0,:]+cos_po*x_split[...,1,:]
        # x_odd=einsum(x_split,stack([cos_po,-sin_po],"... d -> ... 2 d"),
        #              "... len 2 d,... len 2 d->... len 2 d")
        # x_odd=reduce(x_odd,"... 2 d -> ... d ",'sum')
        # x_even=einsum(x_split,stack([sin_po,cos_po],"... d -> ... 2 d"),
        #              "... len 2 d,... len 2 d->... len 2 d")
        # x_even=reduce(x_even,"... 2 d -> ... d ",'sum')
        # x=stack([x_odd,x_even],'... d -> ... 2 d')
        x=torch.stack([x_odd,x_even],dim=-2)
        return rearrange(x,"... 2 d -> ...(d 2)")
