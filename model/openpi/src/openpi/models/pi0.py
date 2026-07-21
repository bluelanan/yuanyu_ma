import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


def _action_prefix_mask(
    prefix_lengths: at.Int[at.Array, " b"], action_horizon: int
) -> at.Bool[at.Array, "b ah"]:
    return jnp.arange(action_horizon)[None, :] < prefix_lengths[:, None]


def _rtc_velocity_strength(
    actions: _model.Actions,
    *,
    rtc_overlap_steps: int,
    rtc_frozen_steps: int,
    rtc_ramp_rate: float,
) -> _model.Actions:
    if rtc_overlap_steps < 0:
        raise ValueError("rtc_overlap_steps must be >= 0")
    if rtc_frozen_steps < 0:
        raise ValueError("rtc_frozen_steps must be >= 0")
    if rtc_frozen_steps > rtc_overlap_steps:
        raise ValueError("rtc_frozen_steps must be <= rtc_overlap_steps")
    if rtc_overlap_steps > actions.shape[1]:
        raise ValueError("rtc_overlap_steps must be <= action_horizon")

    vel_strength = jnp.ones_like(actions)
    if rtc_frozen_steps > 0:
        vel_strength = vel_strength.at[:, :rtc_frozen_steps, :].set(0.0)

    intermediate_steps = rtc_overlap_steps - rtc_frozen_steps
    if intermediate_steps > 0:
        t = jnp.linspace(0.0, 1.0, intermediate_steps + 2)
        ramp = 1.0 - jnp.exp(-rtc_ramp_rate * t)
        ramp = ramp / jnp.maximum(ramp[-1], 1e-8)
        vel_strength = vel_strength.at[:, rtc_frozen_steps:rtc_overlap_steps, :].set(ramp[1:-1][None, :, None])
    return vel_strength


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.action_prefix_len = int(config.action_prefix_len)
        self.use_improved_meanflow = config.use_improved_meanflow
        self.imf_p_mean = config.imf_p_mean
        self.imf_p_std = config.imf_p_std
        self.imf_data_proportion = config.imf_data_proportion
        self.imf_norm_p = config.imf_norm_p
        self.imf_norm_eps = config.imf_norm_eps
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)  # LLM + 图像编码器
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.action_v_out_proj = (
            nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
            if self.use_improved_meanflow
            else None
        )

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        """
        输入:一个Observation对象(图像、机器人状态、语言)
        输出:token embeddings([batch_size, seq_len, emb_dim])、输入掩码([batch_size, seq_len])、自回归掩码([seq_len])
        """
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            # 使用PaliGemma的图像编码器(siglip)将每个图像编码成一系列token embeddings
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            # 使用PaliGemma的语言模型部分将tokenized_prompt转换成token embeddings
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]

        # 整合tokens和掩码
        tokens = jnp.concatenate(tokens, axis=1)  # [batch_size, total_seq_len, emb_dim]
        input_mask = jnp.concatenate(input_mask, axis=1)  # [batch, total_seq_len]
        ar_mask = jnp.array(ar_mask)  # [total_seq_len]
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb  # 时间 embedding 的 MLP 输出，用于 adaRMS（自适应 R均方根 缩放/调制） 条件调制
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def _predict_imf_heads(
        self,
        observation: _model.Observation,
        noisy_actions: _model.Actions,
        interval: at.Float[at.Array, " b"],
        prefix_tokens: at.Float[at.Array, "b p emb"],
        prefix_mask: at.Bool[at.Array, "b p"],
        prefix_ar_mask: at.Bool[at.Array, " p"],
    ) -> tuple[_model.Actions, _model.Actions]:
        """Predict interval-average u and auxiliary instantaneous v."""
        if self.action_v_out_proj is None:
            raise ValueError("Improved MeanFlow heads requested for a Flow Matching model")

        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, noisy_actions, interval
        )
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1

        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )
        action_features = suffix_out[:, -self.action_horizon :]
        # JVP and normalized loss accumulation are more stable in float32.
        u = self.action_out_proj(action_features).astype(jnp.float32)
        v = self.action_v_out_proj(action_features).astype(jnp.float32)
        return u, v

    def _sample_imf_times(
        self,
        time_rng: at.KeyArrayLike,
        end_time_rng: at.KeyArrayLike,
        batch_shape: tuple[int, ...],
    ) -> tuple[at.Float[at.Array, "*b"], at.Float[at.Array, "*b"]]:
        """Sample t >= r and mix interval samples with r=t FM samples."""

        def logit_normal(key):
            normal = jax.random.normal(key, batch_shape, dtype=jnp.float32)
            return jax.nn.sigmoid(normal * self.imf_p_std + self.imf_p_mean)

        first = logit_normal(time_rng)
        second = logit_normal(end_time_rng)
        t = jnp.maximum(first, second)
        r = jnp.minimum(first, second)
        # Match imeanflow/imf.py exactly: use a fixed number of r=t samples
        # in each batch rather than independent Bernoulli draws.
        data_size = int(t.size * self.imf_data_proportion)
        fm_mask = (jnp.arange(t.size) < data_size).reshape(batch_shape)
        return t, jnp.where(fm_mask, t, r)

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        """"计算训练损失(训练过程)"""
        if self.use_improved_meanflow:
            preprocess_rng, noise_rng, time_rng, end_time_rng, prefix_rng = jax.random.split(rng, 5)
        else:
            preprocess_rng, noise_rng, time_rng, prefix_rng = jax.random.split(rng, 4)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)  # train时 执行图像增强

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        
        if self.use_improved_meanflow:
            time, end_time = self._sample_imf_times(time_rng, end_time_rng, batch_shape)
        else:
            time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001 # 不是均匀采样，而是beta分布采样得到时间步，更加偏向于1（噪声更大）
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions   # 使用线性插值构造当前时间步的noisy action
        u_t = noise - actions  # action expert 目标是预测噪声减去真实动作，即残差(速度场 ground truth)

        max_prefix_len = min(self.action_prefix_len, self.action_horizon)
        if max_prefix_len > 0:
            prefix_lengths = jax.random.randint(prefix_rng, batch_shape, minval=0, maxval=max_prefix_len + 1)
            action_prefix_mask = _action_prefix_mask(prefix_lengths.reshape((-1,)), self.action_horizon).reshape(
                actions.shape[:-1]
            )
            x_t = jnp.where(action_prefix_mask[..., None], actions, x_t)
        else:
            action_prefix_mask = jnp.zeros(actions.shape[:-1], dtype=jnp.bool_)

        if self.use_improved_meanflow:
            prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)

            # Predict v at h=0 and use it as the state-space tangent in the
            # total time derivative of the interval-average field u.
            _, tangent_v = self._predict_imf_heads(
                observation,
                x_t,
                jnp.zeros_like(time),
                prefix_tokens,
                prefix_mask,
                prefix_ar_mask,
            )
            tangent_v = jnp.where(action_prefix_mask[..., None], 0.0, tangent_v)

            def u_fn(z_t, t, r):
                return self._predict_imf_heads(
                    observation,
                    z_t,
                    t - r,
                    prefix_tokens,
                    prefix_mask,
                    prefix_ar_mask,
                )

            u, du_dt, v = jax.jvp(
                u_fn,
                (x_t, time, end_time),
                (tangent_v, jnp.ones_like(time), jnp.zeros_like(end_time)),
                has_aux=True,
            )
            interval = (time - end_time)[..., None, None]
            compound_velocity = u + interval * jax.lax.stop_gradient(du_dt)
            target_velocity = jax.lax.stop_gradient(u_t)

            non_prefix_mask = ~action_prefix_mask
            mask = non_prefix_mask[..., None].astype(jnp.float32)
            raw_u = jnp.sum(jnp.square(compound_velocity - target_velocity) * mask, axis=(-2, -1))
            raw_v = jnp.sum(jnp.square(v - target_velocity) * mask, axis=(-2, -1))
            weight_u = jax.lax.stop_gradient((raw_u + self.imf_norm_eps) ** self.imf_norm_p)
            weight_v = jax.lax.stop_gradient((raw_v + self.imf_norm_eps) ** self.imf_norm_p)
            sample_loss = raw_u / weight_u + raw_v / weight_v

            # Broadcast the per-sample iMF objective back to the public
            # [batch, action_horizon] contract. Its mean is exactly the mean
            # per-sample objective while prefix positions remain excluded.
            valid_steps = jnp.maximum(jnp.sum(non_prefix_mask, axis=-1), 1)
            loss_scale = self.action_horizon / valid_steps
            return jnp.where(non_prefix_mask, sample_loss[..., None] * loss_scale[..., None], 0.0)

        # one big forward pass of prefix + suffix at once
        # 前向传播
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        
        # action expert的输入 是带时间步嵌入的噪声动作序列  + observation(state)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        
        # prefix_tokens（包含 image + language）和 suffix_tokens 拼接
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1

        # PaliGemma.llm(...) 做一次大前向，LLM 在其 Transformer 内部就会对图像 token 与语言 token 做交互（即真正的融合）。
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :]) # 预测的速度场(模型的输出是动作的变化率 不是动作本身)
        loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        non_prefix_mask = ~action_prefix_mask
        loss_scale = self.action_horizon / jnp.maximum(jnp.sum(non_prefix_mask, axis=-1, keepdims=True), 1)
        return jnp.where(non_prefix_mask, loss * loss_scale, 0.0)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        action_prefix: at.Float[at.Array, "b ph ad"] | None = None,
        rtc_overlap_steps: int = 0,
        rtc_frozen_steps: int = 0,
        rtc_ramp_rate: float = 5.0,
        action_horizon_before_padding: int | None = None,
    ) -> _model.Actions:
        """生成action(推理过程)"""
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))  # 随机噪声作为初始动作

        vel_strength = jnp.ones_like(noise)
        if action_prefix is not None:
            if rtc_overlap_steps > 0:
                action_horizon_before_padding = action_horizon_before_padding or action_prefix.shape[1]
                if action_horizon_before_padding > action_prefix.shape[1]:
                    raise ValueError("action_horizon_before_padding must be <= provided action_prefix horizon")
                if action_horizon_before_padding < rtc_overlap_steps:
                    raise ValueError("action_horizon_before_padding must be >= rtc_overlap_steps")
                prefix_actions = action_prefix[
                    :, action_horizon_before_padding - rtc_overlap_steps : action_horizon_before_padding, :
                ]
                noise = noise.at[:, :rtc_overlap_steps, :].set(prefix_actions)
                vel_strength = _rtc_velocity_strength(
                    noise,
                    rtc_overlap_steps=rtc_overlap_steps,
                    rtc_frozen_steps=rtc_frozen_steps,
                    rtc_ramp_rate=rtc_ramp_rate,
                )
            else:
                prefix_len = min(self.action_prefix_len, action_prefix.shape[1], self.action_horizon)
                if prefix_len > 0:
                    noise = noise.at[:, :prefix_len, :].set(action_prefix[:, :prefix_len, :])
                    vel_strength = vel_strength.at[:, :prefix_len, :].set(0.0)

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)  
        # llm调用 前向传播，填充KV缓存
        # 这个KV cache是所有layer的key/value缓存
        # [
        # (K_layer0, V_layer0),
        # (K_layer1, V_layer1),
        # ...
        # (K_layer17, V_layer17)
        # ]
        # K [18,1,968,1,256]   V [18,1,968,1,256] 
        # 18——18个block(18层layer)   1——1个batch  968——prefix token 数量  1——num_kv_heads（GQA：KV head 为1个） 256——每个 head 的维度

        def step(carry):
            x_t, time = carry  # x_t——[1,20,32]
            # FM is conditioned on absolute t; iMF is conditioned on the
            # integration interval h=t-r. Uniform sampling uses h=-dt.
            model_time = -dt if self.use_improved_meanflow else time
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(model_time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t * vel_strength, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
