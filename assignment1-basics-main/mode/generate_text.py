from mode.Transformer_LM import Transformer_LM
from mode.tokenizer import tokenizer
from mode.tools import softmax
import torch

model=Transformer_LM()
tokenizer=tokenizer()

context_length=1000
theta=0.5

def generate_text(input_str,max_generate_token,temperal,top_p):
    generated=[]
    end=0
    input_token=tokenizer.encode(input_str)
    if len(input_token)>context_length:
        input_token=input_token[len(input_token)-context_length:]
    input_token=torch.tensor(input_token)
    end_sign=tokenizer.encode("<|endoftext|>")[0]
    while end!=end_sign:
        output=model(input_token,theta,context_length)
        temperal_softmax=softmax(output[...,-1,:]/temperal,dim=-1)
        indices=torch.argsort(temperal_softmax,dim=-1,descending=True)
        top_pro=[]
        sum_p=0
        for i in indices:
            sum_p+=temperal_softmax[i]
            top_pro.append(temperal_softmax[i])
            if sum_p>=top_p:
                break
        # top_pro=softmax(top_pro,-1)
        top_pro=torch.stack(top_pro)
        r=torch.multinomial(top_pro,num_samples=1)
        end=indices[r.item()]
        generated.append(end.item())
        if len(generated)==max_generate_token:
            break
        if len(input_token)<context_length:
            input_token=torch.cat([input_token,end])
        else:
            input_token=input_token[1:]
            input_token=torch.cat([input_token,end])

    return tokenizer.decode(generated)
        
