from collections.abc import Callable,Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults={'lr':lr}
        super().__init__(params, defaults)

    def step(self, closure = None):
        loss=None if closure is None else closure()
        for group in self.param_groups:
            lr=group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue

                state=self.state[p]
                t=state.get('t',0)
                grad=p.grad.data
                p.data-=lr/math.sqrt(t+1)*grad
                state["t"]=t+1

        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, a,b,e,l):
        defaults={
            'lr':a,
            "momentum":b,
            'weight_decay':l,
            'e':e,
        }
        super().__init__(params, defaults)

    def step(self, closure = None):
        loss=None if closure is None else closure()
        for group in self.param_groups:
            lr=group['lr']
            b1,b2=group['momentum'][0],group['momentum'][1]
            l=group['weight_decay']
            e=group['e']
            for p in group['params']:
                if p.grad is None:
                    continue
                state=self.state[p]
                t=state.get('t',0)+1
                m=state.get('m',0)
                v=state.get('v',0)
                grad=p.grad.data
                #weight decay
                p.data-=lr*l*p.data

                state['m']=b1*m+(1-b1)*grad
                state['v']=b2*v+(1-b2)*torch.pow(grad,2)

                a_t=lr*math.sqrt(1-math.pow(b2,t))/(1-math.pow(b1,t))
                state['t']=t
                p.data-=a_t*state['m']/(torch.sqrt(state['v'])+e)

        return loss










# weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
# opt = SGD([weights], lr=100)
# for t in range(100):
#     opt.zero_grad() # Reset the gradients for all learnable parameters.
#     loss = (weights**2).mean() # Compute a scalar loss value.
#     print(loss.cpu().item())
#     loss.backward()
#     opt.step() # Run optimizer step.
# print(weights)

