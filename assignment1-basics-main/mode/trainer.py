import torch
from mode.Transformer_LM import Transformer_LM
from mode.optimizer import AdamW
from tools import load_checkpint,save_checkpoint,datalodaer,cross_entropy,softmax
from pathlib import Path

def train(
        vocab_size:int,context_length:int,num_layers:int,
        d_model:int,num_heads:int,ffn_dim:int,theta,
        a,b,e,l,
        dataset,batch_size,epoch_batch,epochs,out,device
):
    model=Transformer_LM(vocab_size,context_length,num_layers,
            d_model,num_heads,ffn_dim).to(device)
    optimizer=AdamW(model.parameters(),a,b,e,l)
    # datalodaer=datalodaer(dataset,batch_size,data_len)

    for i in range(epochs):
        toatl_loss=0
        for j in range(epoch_batch):
            optimizer.zero_grad()
            data,target=datalodaer(dataset,batch_size,context_length,device)
            output=model(data,theta,context_length)
            loss=cross_entropy(output,target)
            loss.backward()
            optimizer.step()
            toatl_loss+=loss.item()
        print(f"epoch {i} : loss {toatl_loss/epoch_batch}")
        if i%10==0:
            if not Path(out).exists():
                Path(out).mkdir(parents=True,exist_ok=True)
            save_checkpoint(model,optimizer,i,Path(out)/f"checkpoint{i}.pt")
            print(f"save checkpoint to: {out} / checkpoint{i}.pt")
            
