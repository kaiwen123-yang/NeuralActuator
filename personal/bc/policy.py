"""Appendix F BC interfaces. No optimizer choices or training CLI are implicit."""
from dataclasses import dataclass
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from .appendix_f import (ACTIONS, EPOCHS, HEADS, HISTORY, LAYERS, WIDTH,
                         DEMO_MASSES, VARIANTS, require, squared_error)


class TransformerProbe(nn.Module):
    """Shape test only. Reuse the author's actuator code where BC is unspecified.

    No BC weights or hyperparameters are claimed. The 4x128x4, eight tokens
    and five outputs are fixed by Appendix F. The caller must supply the
    remaining choices; the probe never enters train_pair.
    """
    variant: str
    d_ff: int
    dropout: float
    gated_attention: bool
    pooling: str

    @nn.compact
    def __call__(self, x):
        from models.transformer import LearnablePositionalEncoding, TransformerEncoderLayer
        require(self.variant in VARIANTS, "invalid policy branch")
        require(x.ndim == 3 and x.shape[1:] == (HISTORY, 5 if self.variant == "position" else 8),
                "wrong policy input shape")
        require(self.pooling in ("mean", "last"), "unknown pooling")
        x = nn.Dense(WIDTH)(x)
        x = x + LearnablePositionalEncoding(d_model=WIDTH)(HISTORY)
        for i in range(LAYERS):
            x = TransformerEncoderLayer(d_model=WIDTH, num_heads=HEADS, d_ff=self.d_ff,
                                        dropout_rate=self.dropout,
                                        use_gated_attention=self.gated_attention,
                                        name=f"block_{i}")(x, training=False)
        x = nn.LayerNorm()(x)
        return nn.Dense(ACTIONS)(x.mean(axis=1) if self.pooling == "mean" else x[:, -1])


def pair_loss(apply, params, batch, variant, key, reduce_batch):
    """Differentiate with respect to policy parameters only, excluding the front end."""
    require(variant in VARIANTS, "invalid policy branch")
    x = jax.lax.stop_gradient(jnp.asarray(getattr(batch, variant)))
    g = jax.lax.stop_gradient(jnp.asarray(batch.command))
    return reduce_batch(squared_error(apply(params, x, key), g))


@dataclass(frozen=True)
class Evidence:
    """Fields to be supplied with the source training protocol, never inferred from NAD."""
    demonstrations: dict   # Original training CSV SHA-256 -> payload mass in grams
    source_manifest: str
    aperture_mapping: str
    command_timing: str
    action_rate_hz: float
    normalization: str
    architecture: str
    training_recipe: str
    frozen_model_sha256: str
    pretrained_payloads: tuple

    def validate(self):
        require(set(self.demonstrations.values()) == DEMO_MASSES, "missing original BC payloads")
        require(set(self.pretrained_payloads) == DEMO_MASSES | {400}, "missing pretraining coverage")
        for digest in (*self.demonstrations, self.frozen_model_sha256):
            require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                    "missing input digest")
        require(all(str(v or "").strip() for v in (self.source_manifest, self.aperture_mapping,
                self.command_timing, self.normalization, self.architecture, self.training_recipe)),
                "incomplete BC protocol")
        require(np.isfinite(self.action_rate_hz) and self.action_rate_hz > 0, "unknown action rate")


def train_pair(evidence, states, epoch_batches, key_for, reduce_batch, frozen_digest):
    """Training-loop interface for verified data and external original policy states.

    Caller supplies two Flax TrainStates (apply_fn(params, x, key)), their
    optimizer and schedule, original normalization, sampling and RNG scheme.
    epoch_batches yields (CSV digest, Pair) from a verified demonstration.
    Both variants get the exact same windows in each update. No checkpoint,
    normalization or loss weighting defaults are guessed.
    """
    evidence.validate()
    require(set(states) == set(VARIANTS), "need both BC states")
    states = dict(states)
    check = lambda: require(frozen_digest() == evidence.frozen_model_sha256, "changed front end")
    check()
    for epoch in range(EPOCHS):
        count = 0
        for digest, batch in epoch_batches(epoch):
            require(digest in evidence.demonstrations, "input outside the BC demonstration split")
            new_states = {}
            for variant in VARIANTS:
                s = states[variant]
                def loss(params):
                    return pair_loss(s.apply_fn, params, batch, variant,
                                     key_for(epoch, count, variant), reduce_batch)
                value, grads = jax.value_and_grad(loss)(s.params)
                require(np.isfinite(float(value)) and
                        all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads)),
                        "invalid policy update")
                new_states[variant] = s.apply_gradients(grads=grads)
            states = new_states
            count += 1
        require(count > 0, "empty epoch")
        check()
    return states
