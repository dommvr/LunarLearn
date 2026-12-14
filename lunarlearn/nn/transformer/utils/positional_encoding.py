import lunarlearn.core.backend.backend as backend


def apply_rope(Q, K, start_pos: int = 0):
    xp = backend.xp
    seq_len = Q.shape[-2]
    dim = Q.shape[-1]
    pos = xp.arange(start_pos, seq_len + start_pos)[:, None]
    freqs = 1.0 / (10000 ** (xp.arange(0, dim, 2) / dim))
    angles = pos * freqs
    cos = xp.cos(angles)[None, None, :, :]
    sin = xp.sin(angles)[None, None, :, :]

    def rotate(x):
        x_even = x[..., ::2]
        x_odd = x[..., 1::2]
        return xp.stack([-x_odd, x_even], axis=-1).reshape(x.shape)

    Q_rot = Q * cos + rotate(Q) * sin
    K_rot = K * cos + rotate(K) * sin
    return Q_rot, K_rot

def get_alibi_bias(Q, K):
    xp = backend.xp
    n_heads, seq_len = Q.shape[1], Q.shape[2]
    slopes = xp.array([2 ** (-(2 ** -(i + 3))) for i in range(n_heads)], dtype=Q.dtype)
    distance = xp.arange(seq_len)[None, :] - xp.arange(seq_len)[:, None]
    bias = -xp.abs(distance)[None, None, :, :] * slopes[:, None, None, None]
    return bias

def get_relative_position_index(win_h: int, win_w: int):
    xp = backend.xp
    # win_h * win_w relative coordinates
    coords_h = xp.arange(win_h)
    coords_w = xp.arange(win_w)
    coords = xp.stack(xp.meshgrid(coords_h, coords_w, indexing='ij'))  # 2, Wh, Ww
    coords_flatten = coords.reshape(2, -1)  # 2, Wh*Ww
    relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
    relative_coords = relative_coords.permute(1, 2, 0)  # Wh*Ww, Wh*Ww, 2
    relative_coords[:, :, 0] += win_h - 1
    relative_coords[:, :, 1] += win_w - 1
    relative_coords[:, :, 0] *= 2 * win_w - 1
    return relative_coords.sum(-1)  # Wh*Ww, Wh*Ww