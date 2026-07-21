# Copyright 2024 Big Vision Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gemma adaptation for Pi, taken from big_vision.
(这个模块是从 big_vision 中借用的 Gemma 适配器，用于 Pi 模型。)

We follow this einsum axis naming convention:
  B: batch
  T: query length
  S: k/v length
  N: num query heads
  K: num k/v heads

  G: num query heads per k/v head (每个 key/value head 对应的 query head 数量，不必每个 query head 都有独立的 key/value)
    场景1: 计算优化,最终会 concat 回d_model维度
    场景2: 语义上独立的 query,用于不同任务或未来步骤

  H: head dim (每个 attention head 的维度)
  D: d_model ("features")  D = N * H
"""

from collections.abc import Sequence
import dataclasses
from typing import Literal, TypeAlias

import einops
import flax.linen as nn
import jax
import jax.numpy as jnp

import openpi.models.lora as lora
import openpi.shared.array_typing as at
import openpi.training.sharding as sharding

PALIGEMMA_VOCAB_SIZE = 257_152


@dataclasses.dataclass
class Config:
    """定义了 每个expert的超参"""
    width: int # d_model
    depth: int # Transformer block 数量(layer数)
    mlp_dim: int # FeedForward 隐藏层维度
    num_heads: int # Query头数
    num_kv_heads: int # Key/Value 头数
    head_dim: int # 每个 attention head 的维度
    lora_configs: dict[str, lora.LoRAConfig] = dataclasses.field(default_factory=dict) # 可选 LoRA 配置


Variant = Literal["dummy", "gemma_300m", "gemma_300m_lora", "gemma_2b", "gemma_2b_lora"]


def get_config(variant: Variant) -> Config:
    """提供若干预设的 Gemma 配置选项"""
    if variant == "dummy":
        return Config(
            width=64,
            depth=4,
            mlp_dim=128,
            num_heads=8,
            num_kv_heads=1,
            head_dim=16,
        )
    if variant == "gemma_300m":  # action expert默认配置
        # 311M params
        return Config(
            width=1024,
            depth=18,  # 18个Transformer block (每一个block包含一个Attention和一个FeedForward)
            mlp_dim=4096, # Self-Attention之后的FeedForward隐藏层维度
            num_heads=8,
            num_kv_heads=1,  # Key/Value 的头数（使用 Grouped Query Attention，KV 共享）
            head_dim=256,
        )
    if variant == "gemma_2b":  # llm默认配置
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    if variant == "gemma_2b_lora":
        return Config(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={"attn": lora.LoRAConfig(rank=16, alpha=16.0), "ffn": lora.LoRAConfig(rank=16, alpha=16.0)},
        )
    if variant == "gemma_300m_lora":
        # 311M params
        return Config(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
            lora_configs={"attn": lora.LoRAConfig(rank=32, alpha=32.0), "ffn": lora.LoRAConfig(rank=32, alpha=32.0)},
        )
    raise ValueError(f"Unknown variant: {variant}")


@at.typecheck
class RMSNorm(nn.Module):
    """均方根归一化模块 (RMSNorm, Root Mean Square Layer Normalization)
    包含两种模式:
    1. 标准 RMSNorm
    2. 自适应 RMSNorm (Adaptive RMSNorm, AdaRMSNorm)
       通过条件向量cond 调节归一化的缩放和平移参数。

    与训练前对原始数据的归一化不同,属于Transformer block 的一部分,对 模型某一层的 hidden states 做归一化
    (一个是 数据归一化 vs. 网络内部归一化)
    """
    @nn.compact
    def __call__(self, x, cond): # x [batch, seq, hidden]
        dtype = x.dtype  # original dtype, could be half-precision
        var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)  # compute variance in float32
        normed_inputs = jnp.asarray(x * jnp.reciprocal(jnp.sqrt(var + 1e-06)))  # compute normalization in float32
        if cond is None:
            # regular RMSNorm
            scale = self.param("scale", nn.initializers.zeros_init(), (x.shape[-1]))
            normed_inputs = normed_inputs * (
                1 + scale
            )  # scale by learned parameter in float32 (matches Flax implementation)
            return normed_inputs.astype(dtype), None  # return in original dtype

        # adaptive RMSNorm
        # 生成调制(modulation)参数(scale/shift/gate)
        # nn.Dense 将 cond 映射到 embed_dim * 3（scale, shift, gate 三份），然后 split 三份并应用到 normed_inputs 上
        modulation = nn.Dense(x.shape[-1] * 3, kernel_init=nn.initializers.zeros, dtype=dtype)(cond)
        scale, shift, gate = jnp.split(modulation[:, None, :], 3, axis=-1)

        normed_inputs = normed_inputs * (1 + scale) + shift  # AdaRMS(x)=(1+s)⋅RMSNorm(x)+b
        return normed_inputs.astype(dtype), gate  # gate用来调节条件信息注入的强弱?


@at.typecheck
class Embedder(nn.Module):
    """embedding层"""

    vocab_size: int
    embed_dim: int

    def setup(self):
        # input_embedding_table参数形状 (vocab_size, embed_dim)
        self.input_embedding_table = self.param(
            "input_embedding",
            nn.initializers.normal(),
            (self.vocab_size, self.embed_dim),
        )

    def encode(self, x):
        """把token id转成其对应的词向量。
        用输入token索引切片 embedding, 
        然后乘以sqrt(embed_dim) 放缩系数"""
        x = self.input_embedding_table[(x,)]
        x *= jnp.sqrt(self.embed_dim).astype(x.dtype)
        return x

    def decode(self, x):
        """把 hidden vector 转换成 vocab 大小的 logits(未归一化概率)"""
        return jnp.dot(x, self.input_embedding_table.T)


@at.typecheck
class Attention(nn.Module):
    """Attention module. Transformer的核心"""

    configs: Sequence[Config]

    @nn.compact
    def __call__(self, xs, positions, attn_mask, kv_cache):
        """
        xs: x_sequence序列 包含 归一化后的 前缀 和 后缀嵌入 维度均为[batch tokens_num d_model],
                                        前缀 [8,968,2048]; 后缀 [8,20,1024]
        positions:token的位置索引, 包含该token是否是有效的  维度为 [batch, tokens_num] 
        attn_mask: 用于 padding 或 causal mask 维度 为 [batch, 1 ,tokens_num, tokens_num]
        kv_cache: 自回归时把之前的 k/v 拼接到当前 k/v
        """
        # 检查不同的专家 head_dim, num_heads, num_kv_heads 必须一致，因为 最终会把各专家的 q/k/v 拼接(concat)在一起计算 attention
        assert all(config.head_dim == self.configs[0].head_dim for config in self.configs)
        assert all(config.num_heads == self.configs[0].num_heads for config in self.configs)
        assert all(config.num_kv_heads == self.configs[0].num_kv_heads for config in self.configs)

        dtype = next(x.dtype for x in xs if x is not None)  # original dtype, could be half-precision
        qkvs = []  # 存放每个expert计算出的 q/k/v

        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is None:
                continue
            if config.num_kv_heads == config.num_heads: # 如果 KV 头数等于 Query 头数，每个 Query 头都有独立的 KV 头
                qkv_einsum = lora.Einsum( 
                    shape=(3, config.num_heads, config.width, config.head_dim),  # 3表示 q/k/v 三个矩阵 
                    name=_name("qkv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                qkvs.append(qkv_einsum("BSD,3KDH->3BSKH", x))
            else: # Grouped Query Attention(GQA)，KV头数 少于 Query头数，多个Query头 共享 同一组KV头
                q_einsum = lora.Einsum(
                    shape=(config.num_heads, config.width, config.head_dim),
                    name=_name("q_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                    lora_config=config.lora_configs.get("attn"),
                )
                q = q_einsum("BTD,NDH->BTNH", x)  # Q[8, 968, 8, 256] = Σ_d x[8, 968, 2048] * Wq[8, 2048, 256] 一次性完成 投影、多头拆分
                kv_einsum = lora.Einsum(
                    shape=(2, config.num_kv_heads, config.width, config.head_dim),
                    name=_name("kv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                k, v = kv_einsum("BSD,2KDH->2BSKH", x) # K[8, 968, 1, 256], V[8, 968, 1, 256]
                # Q: 8 heads   K/V: 1 head -> 每8个 Query头 共享同一组 KV头
                qkvs.append((q, k, v))

        q, k, v = (jnp.concatenate(y, axis=1) for y in zip(*qkvs, strict=True))
        # 训练时：前缀生成的 Q K V 和 后缀生成的 Q K V 对应拼接得统一的 Q(8, 988, 8, 256)  K(8,988,1,256)  V(8,988,1,256)
        # 推理时：前缀token 后缀token 不同时传入该函数。先传入前缀token， 缓存每一层kv_cache； 再传入后缀token，前缀token以kv_cache的方式传入
        q = _apply_rope(q, positions=positions)
        q *= self.configs[0].head_dim ** -0.5

        k = _apply_rope(k, positions=positions)

        # should still be half-precision here (if input was half-precision)
        assert q.dtype == k.dtype == v.dtype == dtype

        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = jnp.concatenate([cache_k, k], axis=1)
            v = jnp.concatenate([cache_v, v], axis=1)

        q = einops.rearrange(q, "B T (K G) H -> B T K G H", K=self.configs[0].num_kv_heads)
        logits = jnp.einsum("BTKGH,BSKH->BKGTS", q, k, preferred_element_type=jnp.float32) 
        # q(8, 988, 1, 8, 256)  k(8, 988, 1, 256)
        # logits (8,        1,           8,               988, 988) 得到了 每个Q（8个Q） 对 K 的注意力
        #       batch  第几个kv_head  第几个query head   attention matrix 
        #              只有 1 组 K/V       8 个 Q

        if attn_mask.shape != (q.shape[0], 1, q.shape[1], k.shape[1]):
            raise ValueError(
                f"Attention mask with shape {attn_mask.shape} but shapes for q and k are: {q.shape} and {k.shape}"
            )
        # 对attention matrix加 attention mask

        # big_neg = jnp.finfo(logits.dtype).min
        big_neg = -2.3819763e38  # See gemma/modules.py 一个极小值
        masked_logits = jnp.where(attn_mask[:, :, None, :, :], logits, big_neg)  
        # (8, 988, 988)->(8, 1, 1, 988, 988) -> (8, 1, 8, 988, 988)
        # big_neg = -2.3819763e38 等价于 softmax(-∞) = 0  被 mask 掉的位置 完全不会被关注

        probs = jax.nn.softmax(masked_logits, axis=-1).astype(dtype)
        # attention matrix经过 mask和softmax后得到probs
        encoded = jnp.einsum("BKGTS,BSKH->BTKGH", probs, v) # attention matrix * v
        # (8, 988, 1, 8, 256)表示 1个KV group,每组里有8个query head
        
        encoded = einops.rearrange(encoded, "B T K G H -> B T (K G) H")
        # (8, 988, 1, 8, 256) -> (8, 988, 8, 256)

        # xs = [x_prefix, x_suffix]
        # 不同token段，width不同，attention在上面已经一起计算了，但现在FFN要分开做 
        out = []
        start = 0
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                end = start + x.shape[1] # 从encoded里切回各自token段
                out_einsum = lora.Einsum( # 标准 Transformer 的 output projection
                    shape=(config.num_heads, config.head_dim, config.width),
                    name=_name("attn_vec_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=(-3, -2), out_axis=-1),
                    lora_config=config.lora_configs.get("attn"),
                )
                out.append(out_einsum("BTNH,NHD->BTD", encoded[:, start:end]))
                start = end
            else:
                out.append(None)

        return out, (k, v)


@at.typecheck
class FeedForward(nn.Module):
    """Feed forward module."""

    features: int
    hidden_dim: int

    @nn.compact
    def __call__(self, x):
        dtype = x.dtype  # original dtype, could be half-precision
        w_gating = self.param(
            "gating_einsum",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
            (2, self.features, self.hidden_dim),
        ).astype(dtype)
        ff_gate = jnp.dot(x, w_gating[0])
        gate_value = nn.gelu(ff_gate)

        ff1 = jnp.dot(x, w_gating[1])
        activations = gate_value * ff1

        w_linear = self.param(
            "linear",
            nn.initializers.lecun_normal(in_axis=-2, out_axis=-1),
            (self.hidden_dim, self.features),
        ).astype(dtype)
        outputs = jnp.dot(activations, w_linear)
        assert outputs.dtype == dtype
        return outputs


@at.typecheck
class Block(nn.Module):
    """Transformer block."""

    configs: tuple[Config, ...]

    dropout: float = 0.0
    dropout_bdims: tuple[int, ...] = ()

    @nn.compact
    def __call__(self, xs, kv_cache, positions, attn_mask, adarms_cond, deterministic=True):  # noqa: FBT002
        xs = sharding.activation_sharding_constraint(xs)
        drop = nn.Dropout(self.dropout, self.dropout_bdims) if self.dropout else lambda x, _: x

        attn = Attention(configs=self.configs, name="attn")

        pre_attn = []
        gates = []
        for i, x in enumerate(xs):  # 
            if x is not None:
                x, gate = RMSNorm(name=_name("pre_attention_norm", i))(x, adarms_cond[i])  # noqa: PLW2901
            pre_attn.append(x)
            gates.append(gate if x is not None else None)

        pre_attn = sharding.activation_sharding_constraint(pre_attn)
        post_attn, kv_cache = attn(pre_attn, positions, attn_mask, kv_cache)
        post_attn = jax.tree.map(lambda x: drop(x, deterministic), post_attn) # dropout
        post_attn = sharding.activation_sharding_constraint(post_attn)
        xs = [_gated_residual(x, y, gate) for x, y, gate in zip(xs, post_attn, gates, strict=True)]  # gated residual
        xs = sharding.activation_sharding_constraint(xs)

        out = []
        gates = []
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                x, gate = RMSNorm(name=_name("pre_ffw_norm", i))(x, adarms_cond[i])  # noqa: PLW2901
                x = lora.FeedForward(  # noqa: PLW2901
                    features=config.width,
                    hidden_dim=config.mlp_dim,
                    name=_name("mlp", i),
                    lora_config=config.lora_configs.get("ffn"),
                )(x)
            out.append(x)
            gates.append(gate if x is not None else None)

        out = sharding.activation_sharding_constraint(out)
        out = jax.tree.map(lambda x: drop(x, deterministic), out)
        xs = [_gated_residual(x, y, gate) for x, y, gate in zip(xs, out, gates, strict=True)]  # gated residual
        xs = sharding.activation_sharding_constraint(xs)

        return xs, kv_cache


KVCache: TypeAlias = tuple[at.Float[at.Array, "l b _t _k _h"], at.Float[at.Array, "l b _t _v _h"]]
# l: num layers
# b: batch
# _t: 时间步——表示缓存中当前已经存在的 token 序列长度
#     假设当前在第5个时间步，要预测第6个token时，模型只需计算新 token 的 K/V，并拼接在缓存后面 _t = 6
# _k: num kv heads
# _h: head dim

@at.typecheck
class Module(nn.Module):
    """Transformer model, supporting a mixture of different weights for different tokens.
        一个支持多配置的 Transformer 模型模块
    """

    configs: Sequence[Config]  # list of configs, one for each expert
    embed_dtype: str

    dropout: float = 0.0
    dropout_bdims: tuple[int, ...] = ()  # Every float is dropped independently.
    adarms: bool = False

    def setup(self):
        # all experts must have the same depth
        assert all(config.depth == self.configs[0].depth for config in self.configs)

        self.embedder = Embedder(
            vocab_size=PALIGEMMA_VOCAB_SIZE,
            embed_dim=self.configs[0].width,  # embedder for first expert only
            name="embedder",
        )
        block_cls = nn.remat(
            Block,
            prevent_cse=False,
            static_argnums=(5,),  # 0=self, 6=deterministic
            policy=jax.checkpoint_policies.nothing_saveable,
        )
        self.layers = nn.scan(  # self.layers 是一个 通过 nn.scan 包装的 Block
            block_cls,
            variable_axes={"params": 0},
            split_rngs={"params": True, "dropout": True},
            in_axes=(
                0,
                nn.broadcast,
                nn.broadcast,
                nn.broadcast,
                nn.broadcast,
            ),  # 0=kv_cache, 1=positions, 2=mask, 3=adarms_cond, 4=deterministic
            length=self.configs[0].depth,
        )(
            configs=self.configs,
            dropout=self.dropout,
            dropout_bdims=self.dropout_bdims,
        )
        self.final_norms = [RMSNorm(name=_name("final_norm", i)) for i in range(len(self.configs))]

    @at.typecheck
    def embed(self, tokens: at.Int[at.Array, "b t"]) -> at.Float[at.Array, "b t d"]:
        return self.embedder.encode(tokens).astype(self.embed_dtype)

    @at.typecheck
    def __call__(
        self,
        # list of token arrays, one for each expert, or None if that expert should not be run
        embedded: Sequence[at.Float[at.Array, "b _t _d"] | None],
        positions: at.Int[at.Array, "b t"],
        mask: at.Bool[at.Array, "b t s"],
        adarms_cond: Sequence[at.Float[at.Array, "b _d"] | None] | None = None,
        *,
        kv_cache: KVCache | None = None,
        deterministic: bool = True,
    ) -> tuple[Sequence[at.Float[at.Array, "b _t _d"] | None], KVCache]:
        embedded = jax.tree.map(lambda e: e.astype(self.embed_dtype), embedded)  # 前/后缀嵌入 统一成同一精度
        mask = jnp.asarray(mask)[:, None, :, :] # 增加1个维度（batch, 1, seq_len, seq_len）以符合多头attention的输入要求（这里1是 头的维度）
        if adarms_cond is None:
            adarms_cond = [None] * len(self.configs)

        embedded, kv_cache = self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic) # 18层 Transformer block

        assert all(e.dtype == jnp.dtype(self.embed_dtype) for e in embedded if e is not None)

        return [
            f(e, a)[0] if e is not None else e for f, e, a in zip(self.final_norms, embedded, adarms_cond, strict=True)
        ], kv_cache

    def init(self, use_adarms: Sequence[bool]):
        """Convenience method for initializing all parameters, necessary due to the quirks of linen."""
        self.embed(jnp.zeros((1, 1), dtype=jnp.int32))
        self(
            [jnp.zeros((1, 1, c.width)) for c in self.configs],
            jnp.zeros((1, len(self.configs)), dtype=jnp.int32),
            jnp.zeros((1, len(self.configs), len(self.configs)), dtype=bool),
            adarms_cond=[jnp.zeros((1, c.width)) if u else None for u, c in zip(use_adarms, self.configs, strict=True)],
        )


def _apply_rope(x, *, positions, max_wavelength=10_000):
    """Applies RoPE positions [B, L] to x [B, L, H, D]."""
    freq_exponents = (2.0 / x.shape[-1]) * jnp.arange(x.shape[-1] // 2, dtype=jnp.float32)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None] / timescale[None, None, :]
    radians = radians[..., None, :]
    assert radians.dtype == jnp.float32
    # radians.shape = [...,L,1,d=D/2]
    sin, cos = jnp.sin(radians), jnp.cos(radians)
    x1, x2 = jnp.split(x, 2, axis=-1)
    res = jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    assert res.dtype == jnp.float32
    # The original bigvision impl allows RoPE to upcast to float32. It is then immediately downcast again to the cache
    # dtype when in inference mode (but not in training mode). I don't think any of this was intentional. Based on the
    # original DeepMind impl, as well as the widely-used transformers impl, it is ok to always downcast back to bfloat16
    # here.
    return res.astype(x.dtype)


def _name(name, i):
    # we name layers like this because we want the first expert's weights to have no suffix (e.g., "attn"), so that they
    # can be loaded seamlessly from the existing PaliGemma checkpoint. subsequent experts will have a suffix (e.g.,
    # "attn_1") and their weights will be initialized from scratch. in practice, we only use two experts -- PaliGemma,
    # and the action expert.
    if i == 0:
        return name
    return f"{name}_{i}"


def _gated_residual(x, y, gate):
    assert (x is None) == (y is None)
    if x is None:
        return None
    if gate is None:
        return x + y
    return x + y * gate
