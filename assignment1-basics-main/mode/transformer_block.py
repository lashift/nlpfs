import torch
from torch import nn
from einops import einsum,rearrange
from mode.multihead_atten import Multihead_atten
from mode.linear import Linear
from mode.rms import RMS
from mode.swiglu_ffn import SwiGlu_ffn



class Atten_block(nn.Module):
    def __init__(self, d_model:int):
        super().__init__()
        self.q_proj=Linear(d_model,d_model)
        self.k_proj=Linear(d_model,d_model)
        self.v_proj=Linear(d_model,d_model)
        self.output_proj=Linear(d_model,d_model)


class Transformer_block(nn.Module):
    def __init__(self,d_model:int,num_heads:int,d_ff:int):
        super().__init__()
        self.head=num_heads
        self.d_model=d_model
        self.attn=Atten_block(d_model)
        # self.Q=Linear(d_model,d_model)
        # self.K=Linear(d_model,d_model)
        # self.V=Linear(d_model,d_model)
        # self.O=Linear(d_model,d_model)
        self.Mth=Multihead_atten(d_model,num_heads)
        self.ln1=RMS(d_model)
        self.ln2=RMS(d_model)
        self.ffn=SwiGlu_ffn(d_model,d_ff)

    def forward(self,x:torch.Tensor,theta:float,max_sqlen:int):
        x_pn_mh=self.Mth.rope_fwd(self.ln1(x)
                                  ,self.attn.q_proj.weight,self.attn.k_proj.weight,
                                  self.attn.v_proj.weight,self.attn.output_proj.weight,
                                  theta,max_sqlen)
        x=x+x_pn_mh
        x_pn_ffn=self.ffn(self.ln2(x))
        x=x+x_pn_ffn
        return x
