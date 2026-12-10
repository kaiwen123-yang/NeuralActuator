"""Execute one synchronized JAX GPU computation in the same environment as upstream."""
import os
from importlib.metadata import version
import jax
import jax.numpy as jnp
import mujoco.mjx
import optax
import flax

for name in ["jax", "jaxlib", "mujoco", "mujoco-mjx", "flax", "optax"]:
    print(name,version(name))
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"), "JAX devices",jax.devices())
if jax.default_backend() != "gpu":
    raise RuntimeError("JAX default backend is not GPU. Stop before evaluation.")
x = jnp.ones((64,64), dtype=jnp.float32)
y = jax.jit(lambda a: a @ a.T)(x).block_until_ready()
if float(y[0,0]) != 64.0 or any(dev.platform != "gpu" for dev in y.devices()):
    raise RuntimeError("JAX GPU computation failed")
print("Synchronized GPU matrix multiplication passed. This is not a model benchmark.")
