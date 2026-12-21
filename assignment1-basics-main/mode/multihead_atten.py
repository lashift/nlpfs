import torch
from torch import nn
from mode.tools import scaled_dot_product_attention,softmax
from einops import rearrange,einsum
from mode.rope import Rope

class Multihead_atten(nn.Module):
    def __init__(self, d_model:int,num_heads:int):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads

    def forward(self,x:torch.Tensor,Q:torch.Tensor,K:torch.Tensor,V:torch.Tensor
                ,Wo:torch.Tensor,mask:torch.Tensor=None): 
        Q,K,V=x@Q.T,x@K.T,x@V.T
        Q=rearrange(Q,"... sqlen (h d)->... h sqlen d",h=self.num_heads,d=self.d_model//self.num_heads)
        K=rearrange(K,"... sqlen (h d)->... h sqlen d",h=self.num_heads,d=self.d_model//self.num_heads)
        V=rearrange(V,"... sqlen (h d)->... h sqlen d",h=self.num_heads,d=self.d_model//self.num_heads)

        result=scaled_dot_product_attention(Q,K,V,mask)

        return rearrange(result,"... h sqlen d -> ... sqlen (h d)")@Wo.T

    def rope_fwd(self,x:torch.Tensor,Q:torch.Tensor,K:torch.Tensor,V:torch.Tensor
                ,Wo:torch.Tensor,Theta:float,max_len:int,token_position:torch.Tensor=None,
                mask:torch.Tensor=None,
                ):
        rope=Rope(Theta,self.d_model//self.num_heads,max_len)
        Q,K,V=x@Q.T,x@K.T,x@V.T
        Q=rearrange(Q,"... sqlen (h d)->... h sqlen d",h=self.num_heads,d=self.d_model//self.num_heads)
        K=rearrange(K,"... sqlen (h d)->... h sqlen d",h=self.num_heads,d=self.d_model//self.num_heads)
        Q=rope(Q,token_position)
        K=rope(K,token_position)
        V=rearrange(V,"... sqlen (h d)->... h sqlen d",h=self.num_heads,d=self.d_model//self.num_heads)
        
        result=scaled_dot_product_attention(Q,K,V,mask)
        
        return rearrange(result,"... h sqlen d -> ... sqlen (h d)")@Wo.T
        
    

        

