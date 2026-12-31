"""Domain-agnostic token-pooling encoder with bounded block-Cayley metric projection."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_wm.config import ModelConfig


class ResBlock2d(nn.Module):
    """Two-conv GroupNorm + SiLU residual block preserving spatial resolution."""

    def __init__(self, channels: int = 64, groups: int = 8, padding_mode: str = "zeros") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, padding_mode=padding_mode, bias=False
        )
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, padding_mode=padding_mode, bias=False
        )
        self.gn2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


class BlockCayleyMetric(nn.Module):
    """Condition-number-bounded block-wise Cayley metric projection.

    Partitions input features into G groups (in_g each) and maps each group
    independently to out_g = embed_dim // G via M_g = Q_g U_g diag(s_g) V_g^T
    with singular values strictly bounded in (s_min, s_max).
    """

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 128,
        num_groups: int = 4,
        s_min: float = 0.65,
        s_max: float = 2.20,
        seed: int = 20261229,
    ) -> None:
        super().__init__()
        if in_dim % num_groups != 0 or embed_dim % num_groups != 0:
            raise ValueError(
                f"in_dim ({in_dim}) and embed_dim ({embed_dim}) must be divisible by num_groups ({num_groups})"
            )
        self.in_dim = int(in_dim)
        self.embed_dim = int(embed_dim)
        self.num_groups = int(num_groups)
        self.in_g = self.in_dim // self.num_groups
        self.out_g = self.embed_dim // self.num_groups
        if self.in_g > self.out_g:
            raise ValueError(f"Group input dim ({self.in_g}) must be <= group output dim ({self.out_g})")
        self.s_min = float(s_min)
        self.s_max = float(s_max)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        qs = []
        for _ in range(self.num_groups):
            raw = torch.randn(self.out_g, self.in_g, generator=gen, dtype=torch.float32)
            q, r = torch.linalg.qr(raw, mode="reduced")
            signs = torch.diagonal(r).sign()
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            qs.append(q * signs.unsqueeze(0))
        self.register_buffer("iso_q", torch.stack(qs, dim=0))  # (G, out_g, in_g)
        self.register_buffer(
            "eye",
            torch.eye(self.in_g, dtype=torch.float32).unsqueeze(0).expand(self.num_groups, -1, -1).clone(),
        )
        triu_idx = torch.triu_indices(self.in_g, self.in_g, offset=1)
        self.register_buffer("triu_rows", triu_idx[0])
        self.register_buffer("triu_cols", triu_idx[1])
        n_triu = int(triu_idx.shape[1])

        self.skew_u_triu = nn.Parameter(torch.zeros(self.num_groups, n_triu))
        self.skew_v_triu = nn.Parameter(torch.zeros(self.num_groups, n_triu))
        self.sing_logits = nn.Parameter(torch.zeros(self.num_groups, self.in_g))

    def singular_values(self) -> torch.Tensor:
        return self.s_min + (self.s_max - self.s_min) * torch.sigmoid(self.sing_logits.float())

    def _build_skew(self, triu_vals: torch.Tensor) -> torch.Tensor:
        mat = triu_vals.new_zeros((self.num_groups, self.in_g, self.in_g), dtype=torch.float32)
        vals = triu_vals.float()
        mat[:, self.triu_rows, self.triu_cols] = vals
        mat[:, self.triu_cols, self.triu_rows] = -vals
        return mat

    def compute_group_matrices(self) -> torch.Tensor:
        dev_type = self.sing_logits.device.type if self.sing_logits.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            eye = self.eye.float()
            ku = self._build_skew(self.skew_u_triu)
            kv = self._build_skew(self.skew_v_triu)
            u = torch.linalg.solve(eye + ku, eye - ku)  # (G, in_g, in_g)
            v = torch.linalg.solve(eye + kv, eye - kv)  # (G, in_g, in_g)
            s = self.singular_values()  # (G, in_g)
            a = torch.bmm(u * s.unsqueeze(1), v.transpose(-1, -2))  # (G, in_g, in_g)
            m = torch.bmm(self.iso_q.float(), a)  # (G, out_g, in_g)
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            m = self.compute_group_matrices()  # (G, out_g, in_g)
            xg = x.float().reshape(x.shape[0], self.num_groups, self.in_g)
            zg = torch.einsum("bgi,goi->bgo", xg, m)
            return zg.reshape(x.shape[0], self.embed_dim)


class FactorizedTokenEncoder(nn.Module):
    """Multi-query token-pooling encoder with bounded block-Cayley metric projection.

    Applies a lightweight ResNet stem on 48x48 grayscale frames, attention-pools
    spatial features into M tokens, and projects them into the latent space with
    bounded singular values. Uses no final LayerNorm or L2 normalization so latent
    distances remain meaningful for flat-L2 CEM planning.
    """

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c_in = int(self.cfg.in_channels)
        g = int(self.cfg.num_groups)
        self.feat_size = int(self.cfg.img_size) // 2  # 48 -> 24
        self.num_tokens = self.feat_size * self.feat_size
        self.num_queries = int(self.cfg.num_tokens)
        self.embed_dim = int(self.cfg.embed_dim)

        stem_layers: list[nn.Module] = [
            nn.Conv2d(c_in, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(g, 32),
            nn.SiLU(),
        ]
        for _ in range(int(self.cfg.res48_blocks)):
            stem_layers.append(ResBlock2d(32, groups=g))
        stem_layers.extend(
            [
                nn.AvgPool2d(kernel_size=2, stride=2),
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(g, 64),
                nn.SiLU(),
            ]
        )
        for _ in range(int(self.cfg.res24_blocks)):
            stem_layers.append(ResBlock2d(64, groups=g))
        self.stem = nn.Sequential(*stem_layers)

        self.attn_head = nn.Conv2d(64, self.num_queries, kernel_size=1, stride=1, padding=0, bias=False)
        init_log_t = torch.log(torch.full((1, self.num_queries, 1), float(self.cfg.softmax_temp)))
        self.log_temp = nn.Parameter(init_log_t)

        ys = torch.linspace(-1.0, 1.0, self.feat_size)
        xs = torch.linspace(-1.0, 1.0, self.feat_size)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pos_b = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (N, 2)
        self.register_buffer("pos_basis", pos_b)

        self.raw_dim = self.num_queries * 2
        self.metric = BlockCayleyMetric(
            in_dim=self.raw_dim,
            embed_dim=self.embed_dim,
            num_groups=int(self.cfg.metric_groups),
            s_min=float(self.cfg.metric_s_min),
            s_max=float(self.cfg.metric_s_max),
            seed=int(self.cfg.metric_seed) + 1,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _encode_4d_with_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(self.cfg, "invert_input", True):
            x = 1.0 - x
        h = self.stem(x)
        logits = self.attn_head(h)

        dev_type = logits.device.type if logits.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            b, m_q, fh, fw = logits.shape
            if fh != self.feat_size or fw != self.feat_size:
                raise ValueError(
                    f"Expected spatial size ({self.feat_size}, {self.feat_size}), got ({fh}, {fw})"
                )
            flat = logits.float().reshape(b, m_q, fh * fw)
            temp = torch.exp(self.log_temp.float()).clamp(min=0.25, max=4.0)
            w = F.softmax(flat / temp, dim=-1)  # (B, M, N)
            ent = -(w * torch.log(w.clamp(min=1e-12))).sum(dim=-1) / math.log(float(fh * fw))
            tokens = torch.matmul(w, self.pos_basis.float())  # (B, M, 2)
            z = self.metric(tokens.reshape(b, self.raw_dim))
        return z, ent

    def encode_with_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if x.ndim == 5:
            b, t, c, h, w = x.shape
            z, ent = self._encode_4d_with_stats(x.reshape(b * t, c, h, w))
            return z.reshape(b, t, self.embed_dim), {"attn_entropy": ent.reshape(b, t, self.num_queries)}
        if x.ndim == 4:
            z, ent = self._encode_4d_with_stats(x)
            return z, {"attn_entropy": ent}
        raise ValueError(f"Expected 4D or 5D input tensor, got shape {tuple(x.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.encode_with_stats(x)
        return z
