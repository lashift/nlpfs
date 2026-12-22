from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr,AdamW
from cs336_basics.nn_utils import softmax,cross_entropy,clip_gradient
from cs336_basics.annoted_model import An_BasicsTransformerLM
import torch
import timeit
import statistics
import torch.cuda.nvtx as nvtx


def test_time(  
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        batch_size: int,
        warmup_steps: int,
        input_length:int,
        test_steps: int,
        backwoard: bool,
        opt:bool,
        lr: float,
        rope_theta: float | None = 10_000.0,
        ):

    model=An_BasicsTransformerLM(
        vocab_size,
        context_length,
        d_model,
        num_layers,
        num_heads,
        d_ff,
        rope_theta
    ).to('cuda')

    optimizer=AdamW(
        model.parameters(),
        lr=lr
    )

    fwt,bwt,optt=[],[],[]


    with torch.autocast(device_type='cuda',dtype=torch.float16):
        for i in range(warmup_steps+test_steps):
            data=torch.randint(low=0,high=vocab_size,size=(batch_size,input_length)).to('cuda')
            label=torch.randint(low=0,high=vocab_size,size=(batch_size,input_length)).to('cuda')
            if i<warmup_steps:
                optimizer.zero_grad()
                with nvtx.range('warm_up'):
                    

                    r=model(data)

                    loss=cross_entropy(r,label)
                    torch.cuda.synchronize()
                    if backwoard:
                        loss.backward()
                        torch.cuda.synchronize()

                    if backwoard and opt:
                        optimizer.step()
                        torch.cuda.synchronize()

            else:
                optimizer.zero_grad()
                with nvtx.range('forward'):
                    
                    st=timeit.default_timer()
                    r=model(data)
                    with nvtx.range('cross_entropy'):
                        loss=cross_entropy(r,label)
                    torch.cuda.synchronize()
                    fwt.append(timeit.default_timer()-st)

                if backwoard:
                    with nvtx.range('backward'):
                        st=timeit.default_timer()
                        loss.backward()
                        torch.cuda.synchronize()
                        bwt.append(timeit.default_timer()-st)

                if backwoard and opt:
                    with nvtx.range('opt'):
                        st=timeit.default_timer()
                        optimizer.step()
                        torch.cuda.synchronize()
                        optt.append(timeit.default_timer()-st)


    
    print("\n" + "=" * 60)
    print("Model and Benchmark Configuration")
    print("=" * 60)

    config = {
        "GPU": torch.cuda.get_device_name(),
        "Parameters": f"{sum(p.numel() for p in model.parameters()):,}",
        "Vocabulary size": vocab_size,
        "Context length": context_length,
        "Input length": input_length,
        "Model dimension": d_model,
        "FFN dimension": d_ff,
        "Number of layers": num_layers,
        "Number of heads": num_heads,
        "Batch size": batch_size,
        "Warmup steps": warmup_steps,
        "Measurement steps": test_steps,
        "Learning rate": lr,
    }

    for name, value in config.items():
        print(f"{name:<22} {value}")

    print("\n" + "=" * 60)
    print("Performance Results (ms)")
    print("=" * 60)
    print(f"{'Stage':<16}{'Mean':>12}{'Std':>12}{'Samples':>10}")

    for name, times in [
        ("Forward", fwt),
        ("Backward", bwt),
        ("Optimizer", optt),
    ]:
        if times:
            mean = statistics.mean(times) * 1000
            std = (
                f"{statistics.stdev(times) * 1000:.3f}"
                if len(times) > 1 else "N/A"
            )
            print(f"{name:<16}{mean:>12.3f}{std:>12}{len(times):>10}")

    print("=" * 60)
    return fwt,bwt,optt




