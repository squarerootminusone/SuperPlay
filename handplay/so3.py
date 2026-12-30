"""Differentiable JAX SO(3), quaternion, and batched 3x3 matrix helpers for HandPlay."""
import jax.numpy as jnp

F32 = jnp.float32


def mat2quat(R):
    """(B, 3, 3) rotation matrices -> (B, 4) unit quaternions w x y z with w >= 0 (Shepperd's method)."""
    t = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cands = jnp.stack([
        jnp.stack([1 + t, R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1),
        jnp.stack([R[:, 2, 1] - R[:, 1, 2], 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], R[:, 0, 1] + R[:, 1, 0],
                   R[:, 0, 2] + R[:, 2, 0]], -1),
        jnp.stack([R[:, 0, 2] - R[:, 2, 0], R[:, 0, 1] + R[:, 1, 0], 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2],
                   R[:, 1, 2] + R[:, 2, 1]], -1),
        jnp.stack([R[:, 1, 0] - R[:, 0, 1], R[:, 0, 2] + R[:, 2, 0], R[:, 1, 2] + R[:, 2, 1],
                   1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], -1)], 1)          # (B, 4 candidates, 4)
    k = jnp.argmax(jnp.stack([t, R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], -1), -1)
    q = jnp.take_along_axis(cands, k[:, None, None], 1)[:, 0]
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    return q * jnp.where(q[:, :1] < 0, -1.0, 1.0)

def quat_mat(q):
    """Rotation matrices of quaternions (w x y z, normalised here); of normal samples: uniformly random rotations."""
    q = q / norm(q)[:, None]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return jnp.stack([jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                      jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                      jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)

def norm(x, axis=-1):
    return jnp.sqrt(jnp.sum(x * x, axis) + 1e-10)

def mv(R, v):
    """R @ v over the last two / last axis, broadcasting the leading ones."""
    return jnp.sum(R * v[..., None, :], -1)

def mtv(R, v):
    """R^T @ v."""
    return jnp.sum(R * v[..., :, None], -2)

def mm(A, B):
    """A @ B of (..., 3, 3) blocks."""
    return jnp.sum(A[..., :, :, None] * B[..., None, :, :], -2)

def rodrigues(axis, angle):
    """Rotation matrices (B, 3, 3) of angle (B,) about unit axis (B, 3)."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    o = jnp.zeros_like(x)
    K = jnp.stack([jnp.stack([o, -z, y], -1), jnp.stack([z, o, -x], -1), jnp.stack([-y, x, o], -1)], -2)
    s, c = jnp.sin(angle)[:, None, None], jnp.cos(angle)[:, None, None]
    return jnp.eye(3, dtype=F32) + s * K + (1 - c) * mm(K, K)

def quat_mul(p, q):
    """Hamilton products (..., 4) of quaternions (w, x, y, z)."""
    w1, v1, w2, v2 = p[..., :1], p[..., 1:], q[..., :1], q[..., 1:]
    return jnp.concatenate([w1 * w2 - jnp.sum(v1 * v2, -1, keepdims=True), w1 * v2 + w2 * v1 + jnp.cross(v1, v2)], -1)

def quat_exp(th):
    """The unit quaternions (..., 4) of rotation vectors th (..., 3), by series in |th/2|^2: smooth at zero to every
    order (a substep turns the object by well under 0.1 rad, where the series is exact to float precision)."""
    x = 0.25 * jnp.sum(th * th, -1, keepdims=True)
    c = 1.0 - x / 2 + x * x / 24 - x ** 3 / 720
    s = 1.0 - x / 6 + x * x / 120 - x ** 3 / 5040
    return jnp.concatenate([c, 0.5 * s * th], -1)


def heading_mat(R):
    """Gravity-aligned heading rotation R_yaw (B, 3, 3) and (sin_yaw, cos_yaw) from body rotation R (B, 3, 3)."""
    c_raw, s_raw = R[:, 0, 0], R[:, 1, 0]
    n = jnp.sqrt(c_raw * c_raw + s_raw * s_raw + 1e-12)
    c, s = c_raw / n, s_raw / n
    z, o = jnp.zeros_like(c), jnp.ones_like(c)
    Rh = jnp.stack([jnp.stack([c, -s, z], -1),
                    jnp.stack([s, c, z], -1),
                    jnp.stack([z, z, o], -1)], -2)
    return Rh, s, c
