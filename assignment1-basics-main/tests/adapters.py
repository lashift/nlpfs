from __future__ import annotations

import os
from collections.abc import Iterabl
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor

import os
from typing import BinaryIO
import regex as re
import multiprocessing
import json
from torch import nn


from mode.linear import Linear
from mode.embeding import Embeding
from mode.rms import RMS
from mode.swiglu_ffn import SwiGlu_ffn
from mode.rope import Rope
from mode.tools import softmax,scaled_dot_product_attention,cross_entropy,lr_schedule,gradient_cliping,datalodaer,load_checkpint,save_checkpoint
from mode.multihead_atten import Multihead_atten
from mode.transformer_block import Transformer_block
from mode.Transformer_LM import Transformer_LM
from mode.optimizer import AdamW

def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    Given the weights of a Linear layer, compute the transformation of a batched input.

    Args:
        in_dim (int): The size of the input dimension
        out_dim (int): The size of the output dimension
        weights (Float[Tensor, "d_out d_in"]): The linear weights to use
        in_features (Float[Tensor, "... d_in"]): The output tensor to apply the function to

    Returns:
        Float[Tensor, "... d_out"]: The transformed output of your linear module.
    """

    linear=Linear(d_in,d_out)
    linear.weight=weights if weights else linear.weight
    return linear(in_features)


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    Given the weights of an Embedding layer, get the embeddings for a batch of token ids.

    Args:
        vocab_size (int): The number of embeddings in the vocabulary
        d_model (int): The size of the embedding dimension
        weights (Float[Tensor, "vocab_size d_model"]): The embedding vectors to fetch from
        token_ids (Int[Tensor, "..."]): The set of token ids to fetch from the Embedding layer

    Returns:
        Float[Tensor, "... d_model"]: Batch of embeddings returned by your Embedding layer.
    """

    embeding=Embeding(vocab_size,d_model)
    if weights.numel():
        embeding.weights=torch.nn.Parameter(weights)
    return embeding(token_ids)



def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a SwiGLU network, return
    the output of your implementation with these weights.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        d_ff (int): Dimensionality of the up-project happening internally to your swiglu.
        w1_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W1
        w2_weight (Float[Tensor, "d_model d_ff"]): Stored weights for W2
        w3_weight (Float[Tensor, "d_ff d_model"]): Stored weights for W3
        in_features (Float[Tensor, "... d_model"]): Input embeddings to the feed-forward layer.

    Returns:
        Float[Tensor, "... d_model"]: Output embeddings of the same shape as the input embeddings.
    """
    # Example:
    # If your state dict keys match, you can use `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # You can also manually assign the weights
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    swiglu_ffn=SwiGlu_ffn(d_model,d_ff)
    if w1_weight.numel():
        swiglu_ffn.w1=nn.Parameter(w1_weight)
    if w2_weight.numel():
        swiglu_ffn.w2=nn.Parameter(w2_weight)
    if w3_weight.numel():
        swiglu_ffn.w3=nn.Parameter(w3_weight)

    return swiglu_ffn(in_features)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    Given key (K), query (Q), and value (V) tensors, return
    the output of your scaled dot product attention implementation.

    Args:
        Q (Float[Tensor, " ... queries d_k"]): Query tensor
        K (Float[Tensor, " ... keys d_k"]): Key tensor
        V (Float[Tensor, " ... keys d_v"]): Values tensor
        mask (Bool[Tensor, " ... queries keys"] | None): Mask tensor
    Returns:
        Float[Tensor, " ... queries d_v"]: Output of SDPA
    """
    return scaled_dot_product_attention(Q,K,V,mask)


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
) -> Float[Tensor, " ... sequence_length d_model"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This function should not use RoPE.
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_model"]): Tensor to run your implementation on.

    Returns:
        Float[Tensor, " ... sequence_length d_model"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    return Multihead_atten(d_model,num_heads)(in_features,q_proj_weight,k_proj_weight,v_proj_weight,o_proj_weight)


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_model d_model"],
    k_proj_weight: Float[Tensor, " d_model d_model"],
    v_proj_weight: Float[Tensor, " d_model d_model"],
    o_proj_weight: Float[Tensor, " d_model d_model"],
    in_features: Float[Tensor, " ... sequence_length d_model"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_model"]:
    """
    Given the key, query, and value projection weights of a naive unbatched
    implementation of multi-head attention, return the output of an optimized batched
    implementation. This implementation should handle the key, query, and value projections
    for all heads in a single matrix multiply.
    This version of MHA should include RoPE.
    In this case, the RoPE embedding dimension must be the head embedding dimension (d_model // num_heads).
    See section 3.2.2 of Vaswani et al., 2017.

    Args:
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        q_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_model"]): Weights for the output projection
        in_features (Float[Tensor, "... sequence_length d_model"]): Tensor to run your implementation on.
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens

    Returns:
        Float[Tensor, " ... sequence_length d_model"]: Tensor with the output of running your optimized, batched multi-headed attention
        implementation with the given QKV projection weights and input features.
    """
    mthl=Multihead_atten(d_model,num_heads)
    return mthl.rope_fwd(in_features,q_proj_weight,k_proj_weight,v_proj_weight,
                         o_proj_weight,theta,max_seq_len,token_positions)


def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    Run RoPE for a given input tensor.

    Args:
        d_k (int): Embedding dimension size for the query or key tensor.
        theta (float): RoPE parameter.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): Input tensor to run RoPE on.
        token_positions (Int[Tensor, "... sequence_length"]): Tensor of shape (batch_size, sequence_length) with the token positions
    Returns:
        Float[Tensor, " ... sequence_length d_k"]: Tensor with RoPEd input.
    """
    rope=Rope(theta,d_k,max_seq_len)
    return rope(in_query_or_key,token_positions)


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    Given the weights of a pre-norm Transformer block and input features,
    return the output of running the Transformer block on the input features.

    This function should use RoPE.
    Depending on your implementation, you may simply need to pass the relevant args
    to your TransformerBlock constructor, or you may need to initialize your own RoPE
    class and pass that instead.

    Args:
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation.
            The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            Tensor to run your implementation on.

    Returns:
        Float[Tensor, "batch sequence_length d_model"] Tensor with the output of
        running the Transformer block on the input features while using RoPE.
    """
    tran_block=Transformer_block(d_model,num_heads,d_ff)
    if len(weights):
        tran_block.load_state_dict(weights)
    return tran_block(in_features,theta,max_seq_len)


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """Given the weights of a Transformer language model and input indices,
    return the output of running a forward pass on the input indices.

    This function should use RoPE.

    Args:
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\\Theta$ parameter.
        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        in_indices (Int[Tensor, "batch_size sequence_length"]) Tensor with input indices to run the language model on. Shape is (batch_size, sequence_length), where
            `sequence_length` is at most `context_length`.

    Returns:
        Float[Tensor, "batch_size sequence_length vocab_size"]: Tensor with the predicted unnormalized
        next-word distribution for each token.
    """
    transformer_lm=Transformer_LM(vocab_size,context_length,num_layers,
                                  num_heads,d_model,num_heads,d_ff)
    transformer_lm.load_state_dict(weights)
    return transformer_lm(in_indices,rope_theta,context_length)


def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """Given the weights of a RMSNorm affine transform,
    return the output of running RMSNorm on the input features.

    Args:
        d_model (int): The dimensionality of the RMSNorm input.
        eps: (float): A value added to the denominator for numerical stability.
        weights (Float[Tensor, "d_model"]): RMSNorm weights.
        in_features (Float[Tensor, "... d_model"]): Input features to run RMSNorm on. Can have arbitrary leading
            dimensions.

    Returns:
        Float[Tensor,"... d_model"]: Tensor of with the same shape as `in_features` with the output of running
        RMSNorm of the `in_features`.
    """
    rms=RMS(d_model,eps)
    if weights.numel():
        rms.weigts=nn.Parameter(weights)
    return rms(in_features)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """Given a tensor of inputs, return the output of applying SiLU
    to each element.

    Args:
        in_features(Float[Tensor, "..."]): Input features to run SiLU on. Shape is arbitrary.

    Returns:
        Float[Tensor,"..."]: of with the same shape as `in_features` with the output of applying
        SiLU to each element.
    """
    raise NotImplementedError


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.

    Args:
        dataset (np.array): 1D numpy array of integer token IDs in the dataset.
        batch_size (int): Desired batch size to sample.
        context_length (int): Desired context length of each sampled example.
        device (str): PyTorch device string (e.g., 'cpu' or 'cuda:0') indicating the device
            to place the sampled input sequences and labels on.

    Returns:
        Tuple of torch.LongTensors of shape (batch_size, context_length). The first tuple item
        is the sampled input sequences, and the second tuple item is the corresponding
        language modeling labels.
    """
    return datalodaer(dataset,batch_size,context_length,device)


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    Given a tensor of inputs, return the output of softmaxing the given `dim`
    of the input.

    Args:
        in_features (Float[Tensor, "..."]): Input features to softmax. Shape is arbitrary.
        dim (int): Dimension of the `in_features` to apply softmax to.

    Returns:
        Float[Tensor, "..."]: Tensor of with the same shape as `in_features` with the output of
        softmax normalizing the specified `dim`.
    """
    return softmax(in_features,dim)


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """Given a tensor of inputs and targets, compute the average cross-entropy
    loss across examples.

    Args:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] is the
            unnormalized logit of jth class for the ith example.
        targets (Int[Tensor, "batch_size"]): Tensor of shape (batch_size,) with the index of the correct class.
            Each value must be between 0 and `num_classes - 1`.

    Returns:
        Float[Tensor, ""]: The average cross-entropy loss across examples.
    """
    return cross_entropy(inputs,targets)


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """Given a set of parameters, clip their combined gradients to have l2 norm at most max_l2_norm.

    Args:
        parameters (Iterable[torch.nn.Parameter]): collection of trainable parameters.
        max_l2_norm (float): a positive value containing the maximum l2-norm.

    The gradients of the parameters (parameter.grad) should be modified in-place.
    """
    return gradient_cliping(parameters,max_l2_norm)


def get_adamw_cls() -> Any:
    """
    Returns a torch.optim.Optimizer that implements AdamW.
    """
    return AdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    return lr_schedule(it,max_learning_rate,min_learning_rate,warmup_iters,cosine_cycle_iters)


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    Given a model, optimizer, and an iteration number, serialize them to disk.

    Args:
        model (torch.nn.Module): Serialize the state of this model.
        optimizer (torch.optim.Optimizer): Serialize the state of this optimizer.
        iteration (int): Serialize this value, which represents the number of training iterations
            we've completed.
        out (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialize the model, optimizer, and iteration to.
    """
    save_checkpoint(model,optimizer,iteration,out)


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Given a serialized checkpoint (path or file-like object), restore the
    serialized state to the given model and optimizer.
    Return the number of iterations that we previously serialized in
    the checkpoint.

    Args:
        src (str | os.PathLike | BinaryIO | IO[bytes]): Path or file-like object to serialized checkpoint.
        model (torch.nn.Module): Restore the state of this model.
        optimizer (torch.optim.Optimizer): Restore the state of this optimizer.
    Returns:
        int: the previously-serialized number of iterations.
    """
    return load_checkpint(src,model,optimizer)


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """Given a vocabulary, a list of merges, and a list of special tokens,
    return a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
            to bytes (token bytes)
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
            representing that <token1> was merged with <token2>.
            Merges are ordered by order of creation.
        special_tokens (list[str] | None): A list of string special tokens for the tokenizer. These strings will never
            be split into multiple tokens, and will always be kept as a single token.

    Returns:
        A BPE tokenizer that uses the provided vocab, merges, and special tokens.
    """
    raise NotImplementedError


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Given the path to an input corpus, run train a BPE tokenizer and
    output its vocabulary and merges.

    Args:
        input_path (str | os.PathLike): Path to BPE tokenizer training data.
        vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
        special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.
            These strings will never be split into multiple tokens, and will always be
            kept as a single token. If these special tokens occur in the `input_path`,
            they are treated as any other string.

    Returns:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                The trained tokenizer vocabulary, a mapping from int (token ID in the vocabulary)
                to bytes (token bytes)
            merges:
                BPE merges. Each list item is a tuple of bytes (<token1>, <token2>),
                representing that <token1> was merged with <token2>.
                Merges are ordered by order of creation.
    """

    def find_chunk_bounderies(
            file:BinaryIO,
            desire_chunks:int,
            sepcial_token:bytes
    )->list[int]:
        assert isinstance(sepcial_token,bytes),"special token must be bytes"

        file.seek(0,os.SEEK_END)
        file_size=file.tell()
        file.seek(0)

        chunk_size=file_size//desire_chunks
        chunk_bunderies=[i*chunk_size for i in range(desire_chunks+1)]
        chunk_bunderies[-1]=file_size

        mini_chunk_size=4096

        for bi in range(1,len(chunk_bunderies)-1):
            initial_position=chunk_bunderies[bi]
            file.seek(initial_position)

            while True:
                mini_chunk=file.read(mini_chunk_size)

                if mini_chunk==b"":
                    chunk_bunderies[bi]=file_size
                    break

                found_at=mini_chunk.find(sepcial_token)

                if found_at!=-1:
                    chunk_bunderies[bi]=initial_position+found_at
                    break

                initial_position+=mini_chunk_size
                
        return sorted(set(chunk_bunderies))

    def pre_token_part(
            part:str,
            special_token:list[str]
    )->dict[tuple[int,...],int]:
            PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
            # lines=part.split(special_token)
            pattern="|".join(map(re.escape,special_token))
            lines=re.split(pattern,part)
            line_parts=[re.findall(PAT,line) for line in lines]
            d={}
            for line_part in line_parts:
                for word in line_part:
                    eword=tuple(list(word.encode('utf-8')))
                    if eword in d:
                        d[eword]+=1
                    else:
                        d[eword]=1
            return d  


    with open(input_path,'rb') as f:
        num_process=4
        boundries=find_chunk_bounderies(f,num_process,bytes([special_tokens[0]]))
        chunks=[]

        for start,end in zip(boundries[:-1],boundries[1:]):
            f.seek(start)
            chunk=f.read(end-start).decode("utf-8",errors="ignore")
            chunks.append((chunk,special_tokens))

        
        pool=multiprocessing.Pool(processes=num_process)
        result=pool.starmap(pre_token_part,chunks)

        total_dict={}
        for dict_part in result:
            for key,value in dict_part.items():
                if key in total_dict:
                    total_dict[key]+=value
                else:
                    total_dict[key]=value


        token_pair_dict={}

        for key,value in total_dict.items():
            for i in range(len(key)-1):
                if key[i:i+2] in token_pair_dict:
                    token_pair_dict[key[i:i+2]]+=value
                else:
                    token_pair_dict[key[i:i+2]]=value
            # i=0
            # for b in key:#b为整数
            #     if i==0:
            #         pre=b
            #         i=1
            #         continue
            #     if (pre,b) in token_pair_dict:
            #         token_pair_dict[(pre,b)]+=value
            #     else:
            #         token_pair_dict[(pre,b)]=value
            #     pre=b

        merge=[]

        vocab={}
        v_index=0
        for i in range(256):
            # vocab.append(bytes([i]))
            vocab[v_index]=bytes([i])
            v_index+=1

        # vocab.append("<|endoftext|>".encode('utf-8'))
        vocab[v_index]="<|endoftext|>".encode('utf-8')
        v_index+=1

        max_vcb_size=10000

        while len(vocab)<max_vcb_size:
            # token_pair_dict=sorted(token_pair_dict.items(),key=lambda x: x[1],reverse=True)
            # max_num_pair=min(token_pair_dict)
            if token_pair_dict=={}:
                break
            max_key,_=max(token_pair_dict.items(),key=lambda x:(x[1],x[0]))

            # merge.append(max_key)
            merge.append((vocab[max_key[0]],vocab[max_key[1]]))

            # new_bytes=[]
            # for i in max_num_pair:
            #     if isinstance(i,list):
            #         for j in i :
            #             new_bytes.append(j)
            #     else:
            #         new_bytes.append(i)
            new_bytes=vocab[max_key[0]]+vocab[max_key[1]]
            # vocab.append(new_bytes)
            vocab[v_index]=new_bytes
            v_index+=1
            token_id=len(vocab)-1

            del token_pair_dict[max_key]

            word_delete_key=[]
            word_add_dict={}
            for word,value in total_dict.items():
                new_word=[]
                flag=0
                skip=0
                for i in range(len(word)-1):
                    if skip==1:
                        skip=0
                        continue
                    if word[i:i+2]!=max_key:
                        new_word.append(word[i])
                        continue
                    flag=1
                    new_word.append(token_id)
                    skip=1
                    # if i!=0:
                    #     if (word[i-1],token_id) in token_pair_dict:
                    #         token_pair_dict[(word[i-1],token_id)]+=value
                    #     else:
                    #         token_pair_dict[(word[i-1],token_id)]=value
                    #     token_pair_dict[(word[i-1],max_key[0])]-=value
                    # if i+2<len(word):
                    #     if (token_id,word[i+2]) in token_pair_dict:
                    #         token_pair_dict[(token_id,word[i+2])]+=value
                    #     else:
                    #         token_pair_dict[(token_id,word[i+2])]=value
                    #     token_pair_dict[(max_key[1],word[i+2])]-=value
                if flag==1:
                    if skip!=1:
                        new_word.append(word[-1])
                    # del total_dict[word]
                    word_delete_key.append(word)
                    # total_dict[tuple(new_word)]=value
                    word_add_dict[tuple(new_word)]=value
                    for i in range(len(new_word)):
                        if new_word[i]==token_id:
                            if i-1>=0:
                                if new_word[i-1]!=token_id:
                                    if (new_word[i-1],max_key[0]) in token_pair_dict:
                                        token_pair_dict[(new_word[i-1],max_key[0])]-=value
                                        if token_pair_dict[(new_word[i-1],max_key[0])]==0:
                                            del token_pair_dict[(new_word[i-1],max_key[0])]
                                    if (new_word[i-1],token_id) in token_pair_dict:
                                        token_pair_dict[(new_word[i-1],token_id)]+=value
                                    else:
                                        token_pair_dict[(new_word[i-1],token_id)]=value
                            if i+1<len(new_word):
                                if new_word[i+1]!=token_id:
                                    if (max_key[1],new_word[i+1]) in token_pair_dict:
                                        token_pair_dict[(max_key[1],new_word[i+1])]-=value
                                        if token_pair_dict[(max_key[1],new_word[i+1])]==0:
                                            del token_pair_dict[(max_key[1],new_word[i+1])]
                                    if (token_id,new_word[i+1]) in token_pair_dict:
                                        token_pair_dict[(token_id,new_word[i+1])]+=value
                                    else:
                                        token_pair_dict[(token_id,new_word[i+1])]=value
                                else:
                                    if (max_key[1],max_key[0]) in token_pair_dict:
                                        token_pair_dict[(max_key[1],max_key[0])]-=value
                                        if token_pair_dict[(max_key[1],max_key[0])]==0:
                                            del token_pair_dict[(max_key[1],max_key[0])]
                                    if (token_id,token_id) in token_pair_dict:
                                        token_pair_dict[(token_id,token_id)]+=value
                                    else:
                                        token_pair_dict[(token_id,token_id)]=value
            for key in word_delete_key:
                del total_dict[key]
            for key,value in word_add_dict.items():
                total_dict[tuple(key)]=value


                    
                # i=word.find(new_bytes)
                # if i!=-1:
                #     if i!=0:
                #         if (word[i-1],token_id) in token_pair_dict:
                #             token_pair_dict[(word[i-1],token_id)]+=value
                #         else:
                #             token_pair_dict[(word[i-1],token_id)]=value
                #         token_pair_dict[(word[i-1],max_key[0])]-=value
                #     if i+len(new_bytes)<len(word):
                #         if (token_id,word[i+len(new_bytes)]) in token_pair_dict:
                #             token_pair_dict[(token_id,word[i+len(new_bytes)])]+=value
                #         else:
                #             token_pair_dict[(token_id,word[i+len(new_bytes)])]=value
                #         token_pair_dict[(max_key[1],word[i+len(new_bytes)])]-=value
    print('total dict')
    print(total_dict)
    print('merge')
    print(merge)
    print('vocab')
    print(vocab)
    # 辅助函数：把 bytes 转换为 JSON 友好的字符串
    # def byte_to_json_str(b):
    #     try:
    #         return b.decode('ascii')
    #     except UnicodeDecodeError:
    #         return repr(b)[2:-1]  # 转为 \x... 形式的字符串

    # # 1. 转换 vocab 表：把字典的 value (bytes) 转成可读字符串
    # vocab_serializable = {str(k): byte_to_json_str(v) for k, v in vocab.items()}

    # # 2. 转换 merge 表：现在 merge 里的每个元素已经是 (bytes, bytes)
    # merge_serializable = []
    # for pair in merge:
    #     # pair[0] 和 pair[1] 都是 bytes
    #     left_str = byte_to_json_str(pair[0])
    #     right_str = byte_to_json_str(pair[1])
    #     merge_serializable.append([left_str, right_str])

    # # 3. 组装要保存的数据
    # json_data = {
    #     "vocab": vocab_serializable,
    #     "merge": merge_serializable
    # }

    # # 4. 写入 JSON 文件
    # filename=os.path.splitext(os.path.basename(file_path))[0]
    # output_filename = f"{filename}-bpe_tokenizer_model.json"
    # with open(output_filename, "w", encoding="utf-8") as f:
    #     json.dump(json_data, f, ensure_ascii=False, indent=4)

    # print(f"分词器模型已成功保存至 {output_filename}！")

    return (vocab,merge)

