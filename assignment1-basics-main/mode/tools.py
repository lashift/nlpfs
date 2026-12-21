import torch
from torch import nn
from einops import einsum
import math
import random
import numpy as np

def softmax(x:torch.Tensor,d:int)->torch.Tensor:
    x_max=x.max(dim=d,keepdim=True).values
    x=x-x_max
    # x_exp=torch.sum(torch.exp(x),dim=d,keepdim=True)
    x_exp=torch.exp(x)
    x_exp_sum=torch.sum(x_exp,dim=d,keepdim=True)
    return x_exp/x_exp_sum

def scaled_dot_product_attention(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,mask:torch.Tensor)->torch.Tensor:
    d=q.shape[-1]
    if not mask.numel():
        q_len=q.shape[-2]
        k_len=k.shape[-2]
        mask=torch.triu(torch.full((q_len,k_len),float('-inf')),diagonal=1).to(q.device)
    atten_score=softmax(mask+einsum(q,k,"... q_len d,... k_len d -> ... q_len k_len")/math.sqrt(d)
                        ,d=-1)
    return einsum(atten_score,v,
                  "... q_len k_len,... k_len d->... q_len d")


def cross_entropy(x:torch.Tensor,index:torch.Tensor):
    x_max=x.max(dim=-1,keepdim=True).values
    x=x-x_max
    x_up=torch.gather(x,dim=-1,index=index.unsqueeze(-1)).squeeze(-1)
    # x_low=torch.log(
    #     torch.sum(torch.exp(x),dim=-1)
    # )
    x_low=torch.logsumexp(x,dim=-1)
    return (x_low-x_up).mean()


def lr_schedule(t,a_max,a_min,t_w,t_c):
    if t<0:
        raise AttributeError
    if t<t_w:
        return t/t_w*a_max
    elif t<=t_c:
        return a_min+(1+math.cos(math.pi*(t-t_w)/(t_c-t_w)))*(a_max-a_min)/2
    else:
        return a_min


def gradient_cliping(x,M,eps=1e-6):
    sum_g=0
    for params in x:
        if params.grad is None:
            continue
        sum_g+=torch.sum(params.grad.data**2)

    sum_g=torch.sqrt(sum_g)
    if sum_g<M:
        return
    else:
        for params in x:
            if params.grad is None:
                continue
            params.grad.data*=M/(sum_g+eps)
        
def datalodaer(dataset,batch_size,context_length,device):
    index=random.choices(
    range(0, len(dataset) - context_length),
    k=batch_size
)
    train_data,train_target=[],[]
    for i in index:
        train_data.append(dataset[i:i+context_length])
        train_target.append(dataset[i+1:i+context_length+1])
    train_data=torch.from_numpy(np.stack(train_data))
    train_target=torch.from_numpy(np.stack(train_target))
    return train_data.to(device),train_target.to(device)


def save_checkpoint(model,optimizer,iteration,out):
    checkpoint={
        "model":model.state_dict(),
        "optimizer":optimizer.state_dict(),
        "step":iteration
    }
    torch.save(checkpoint,out)

def load_checkpint(src,model,optimizer):
    checkpoint=torch.load(src)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    return checkpoint['step']