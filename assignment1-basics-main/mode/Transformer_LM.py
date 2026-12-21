import torch
from torch import nn
from mode.embeding import Embeding
from mode.transformer_block import Transformer_block
from mode.rms import RMS
from mode.linear import Linear
from mode.tools import softmax

class Transformer_LM(nn.Module):
    def __init__(self,vocab_size:int,context_length:int,num_layers:int,
                 d_model:int,num_heads:int,ffn_dim:int):
        super().__init__()
        self.context_length=context_length
        self.embeding=Embeding(vocab_size,context_length)
        self.layers=nn.ModuleList([
            Transformer_block(d_model,num_heads,ffn_dim) for i in range(num_layers)
        ])
        self.ln_final=RMS(d_model)
        self.lm_head=Linear(d_model,context_length)

    def forward(self,x:torch.Tensor,theta:float,max_sqlen:int):
        x=self.embeding(x)
        for layer in self.layers:
            x=layer(x,theta,max_sqlen)
        return softmax(self.lm_head(self.ln_final(x)),self.context_length)