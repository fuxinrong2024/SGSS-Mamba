import math
from functools import partial
from typing import Optional, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, trunc_normal_

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    pass

try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
except Exception:
    pass

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"


# ==============================================================================
# Adaptive Haar Subband Modulation (AHSM)
# ==============================================================================
class AHSM(nn.Module):
    """
    数学正交的 2D 离散 Haar 小波变换及逆小波重构 (IDWT)
    通过频带自适应门控动态加权，使用标准数学重构规避插值混叠
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.band_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, max(dim // 4, 16), 1),
            nn.GELU(),
            nn.Conv2d(max(dim // 4, 16), 4, 1),
            nn.Sigmoid()
        )
        self.edge_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU()
        )

    def _dwt(self, x):
        x01 = x[:, :, 0::2, :] / 2.0
        x02 = x[:, :, 1::2, :] / 2.0
        x_low = x01 + x02
        x_high = x01 - x02
        
        LL = x_low[:, :, :, 0::2] + x_low[:, :, :, 1::2]
        LH = x_low[:, :, :, 0::2] - x_low[:, :, :, 1::2]
        HL = x_high[:, :, :, 0::2] + x_high[:, :, :, 1::2]
        HH = x_high[:, :, :, 0::2] - x_high[:, :, :, 1::2]
        return LL, LH, HL, HH

    def _idwt(self, LL, LH, HL, HH):
        B, C, H, W = LL.shape
        x = torch.zeros(B, C, H * 2, W * 2, device=LL.device, dtype=LL.dtype)
        
        x_low = torch.zeros(B, C, H, W * 2, device=LL.device, dtype=LL.dtype)
        x_low[:, :, :, 0::2] = LL + LH
        x_low[:, :, :, 1::2] = LL - LH
        
        x_high = torch.zeros(B, C, H, W * 2, device=LL.device, dtype=LL.dtype)
        x_high[:, :, :, 0::2] = HL + HH
        x_high[:, :, :, 1::2] = HL - HH
        
        x[:, :, 0::2, :] = x_low + x_high
        x[:, :, 1::2, :] = x_low - x_high
        return x

    def forward(self, x):
        B, C, H, W = x.shape
        pad_h = H % 2
        pad_w = W % 2
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            
        LL, LH, HL, HH = self._dwt(x)
        
        gates = self.band_gate(x)
        LL = LL * (1.0 + gates[:, 0:1])
        LH = LH * (1.0 + gates[:, 1:2])
        HL = HL * (1.0 + gates[:, 2:3])
        HH = HH * (1.0 + gates[:, 3:4])
        
        zero_ll = torch.zeros_like(LL)
        high_rec = self._idwt(zero_ll, LH, HL, HH)
        if pad_h != 0 or pad_w != 0:
            high_rec = high_rec[:, :, :H, :W]
            
        return self.edge_conv(high_rec)


class PSFM(nn.Module):
    """
    Progressive State-Guided Frequency Modulation (PSFM).

    A compact state is updated from the current stage's semantic statistics,
    high-frequency energy, and the previous stage state. The resulting scalar
    route is shared by all blocks in the stage, avoiding repeated block-level
    frequency MLPs.
    """
    def __init__(self, dim, state_dim=16):
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim

        # One low-dimensional projection replaces a full channel-wise gate.
        self.input_proj = nn.Conv2d(dim + 1, state_dim, kernel_size=1, bias=True)
        self.state_update = nn.Sequential(
            nn.Linear(state_dim * 2, state_dim),
            nn.GELU(),
            nn.Linear(state_dim, state_dim),
        )
        self.state_mix = nn.Parameter(torch.tensor(0.0))
        self.route = nn.Sequential(
            nn.Linear(state_dim, max(state_dim // 2, 4)),
            nn.GELU(),
            nn.Linear(max(state_dim // 2, 4), 1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _high_frequency_energy(x):
        """Parameter-free local high-frequency statistic for the stage state."""
        dh = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        dv = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        dh = F.pad(dh, (0, 0, 0, 1))
        dv = F.pad(dv, (0, 1, 0, 0))
        return (dh + dv).mean(dim=1, keepdim=True)

    def forward(self, x, previous_state=None):
        # VSSM features are [B, H, W, C].
        x_img = x.permute(0, 3, 1, 2).contiguous()
        edge_energy = self._high_frequency_energy(x_img)
        state_input = torch.cat([x_img, edge_energy], dim=1)
        current = F.adaptive_avg_pool2d(self.input_proj(state_input), 1).flatten(1)

        if previous_state is None:
            previous_state = torch.zeros_like(current)

        candidate = self.state_update(torch.cat([current, previous_state], dim=1))
        mix = torch.sigmoid(self.state_mix)
        state = mix * previous_state + (1.0 - mix) * candidate
        route = self.route(state).view(x.shape[0], 1, 1, 1)
        return route, state


class StageSpectralGate(nn.Module):
    """Backward-compatible local gate for standalone VSS blocks."""
    def __init__(self, dim):
        super().__init__()
        self.router = PSFM(dim)

    def forward(self, x):
        route, _ = self.router(x.permute(0, 2, 3, 1).contiguous())
        return route


# ==============================================================================
# 改法 1 核心: 连续频域谱调制模块 (Soft Adaptive Frequency Gating Block)
# ==============================================================================
class SS_VSS(nn.Module):
    """
    Spectral-spatial visual state-space block with an AHSM residual branch.
    """
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
        spectral_gate: Optional[nn.Module] = None,
        use_local_gate: bool = True,
        use_ahsm: bool = True,
        robust_frequency: bool = False,
        **kwargs
    ):
        super().__init__()
        legacy_use_ahsm = kwargs.pop("use_af_vss", None)
        if legacy_use_ahsm is not None:
            use_ahsm = legacy_use_ahsm
        self.use_ahsm = use_ahsm
        self.robust_frequency = robust_frequency
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        
        # Disabled ablations do not retain unused frequency parameters.
        self.ahsm = AHSM(hidden_dim) if use_ahsm else nn.Identity()
        
        # 动态频域软门控 (Dynamic Spectral Gate)
        # 输入空间与通道统计量，动态输出该层的连续调制系数
        self.spectral_gate = (
            spectral_gate if spectral_gate is not None else (
                StageSpectralGate(hidden_dim)
                if use_local_gate and use_ahsm else None
            )
        )
        
        # 基础可学习标量初值，初始化为 0.05 保证启动平稳
        self.base_scale = nn.Parameter(torch.tensor(0.05))
        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor, stage_weight: Optional[torch.Tensor] = None):
        residual = input
        x_norm = self.ln_1(input)  # [B, H, W, C]
        
        # 1. 骨干 Mamba 空间序列状态空间建模
        x_ssm = self.self_attention(x_norm)

        # The ablation path keeps the SS2D backbone and removes only the
        # frequency residual, so component comparisons remain meaningful.
        if not self.use_ahsm:
            return residual + self.drop_path(x_ssm)
        
        # 2. 频域小波正交提取与连续软门控动态加权
        x_img = x_ssm.permute(0, 3, 1, 2).contiguous()
        high_edge = self.ahsm(x_img)
        
        # 自适应计算连续频域调制系数: [B, 1, 1, 1]
        if stage_weight is not None:
            dyn_weight = stage_weight
        elif self.spectral_gate is not None:
            dyn_weight = self.spectral_gate(x_img)
        else:
            dyn_weight = x_img.new_ones((x_img.shape[0], 1, 1, 1))
        
        # The robust candidate bounds the frequency residual to avoid
        # amplifying noisy high-frequency responses on difficult folds.
        if self.robust_frequency:
            frequency_scale = 0.1 * torch.sigmoid(self.base_scale)
        else:
            frequency_scale = self.base_scale

        # 3. 连续平滑注入，不破坏 Mamba 残差方差
        x_out = x_ssm + (frequency_scale * dyn_weight * high_edge).permute(0, 2, 3, 1)
        return residual + self.drop_path(x_out)


class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm:
            x = self.norm(x)
        return x


class PatchMerging2D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        B, H, W, C = x.shape
        SHAPE_FIX = [-1, -1]
        if W % 2 != 0 or H % 2 != 0:
            SHAPE_FIX = [H // 2, W // 2]
        
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        
        if SHAPE_FIX[0] > 0:
            x0 = x0[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x1 = x1[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x2 = x2[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x3 = x3[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
        
        x = torch.cat([x0, x1, x2, x3], -1)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim * 2
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', 
                      p1=self.dim_scale, p2=self.dim_scale, c=C//self.dim_scale)
        x = self.norm(x)
        return x


class Final_PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        B, H, W, C = x.shape
        x = self.expand(x)
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', 
                      p1=self.dim_scale, p2=self.dim_scale, c=C//self.dim_scale)
        x = self.norm(x)
        return x


class VSSLayer(nn.Module):
    def __init__(
        self, 
        dim, 
        depth, 
        drop_path=0., 
        norm_layer=partial(nn.LayerNorm, eps=1e-6), 
        downsample=None, 
        use_checkpoint=False, 
        d_state=16,
        state_dim=16,
        use_ahsm=True,
        use_psfm=True,
        robust_frequency=False,
        **kwargs,
    ):
        super().__init__()
        use_ahsm = kwargs.pop("use_af_vss", use_ahsm)
        use_psfm = kwargs.pop("use_pfsr", use_psfm)
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.use_psfm = use_psfm
        self.psfm = (
            PSFM(dim, state_dim=state_dim)
            if use_psfm else None
        )
        
        self.blocks = nn.ModuleList([
            SS_VSS(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                d_state=d_state,
                use_local_gate=False,
                use_ahsm=use_ahsm,
                robust_frequency=robust_frequency,
                **kwargs
            )
            for i in range(depth)])

        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x, previous_state=None):
        if self.use_psfm:
            stage_weight, state = self.psfm(x, previous_state)
        else:
            stage_weight = x.new_ones((x.shape[0], 1, 1, 1))
            state = None
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, stage_weight)
            else:
                x = blk(x, stage_weight)
        if self.downsample:
            x = self.downsample(x)
        return x, state


class VSSLayer_up(nn.Module):
    def __init__(
        self, 
        dim, 
        depth, 
        drop_path=0., 
        norm_layer=partial(nn.LayerNorm, eps=1e-6), 
        upsample=None, 
        use_checkpoint=False, 
        d_state=16,
        state_dim=16,
        use_ahsm=True,
        use_psfm=True,
        robust_frequency=False,
        **kwargs,
    ):
        super().__init__()
        use_ahsm = kwargs.pop("use_af_vss", use_ahsm)
        use_psfm = kwargs.pop("use_pfsr", use_psfm)
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.use_psfm = use_psfm
        self.psfm = (
            PSFM(dim, state_dim=state_dim)
            if use_psfm else None
        )
        
        self.blocks = nn.ModuleList([
            SS_VSS(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                d_state=d_state,
                use_local_gate=False,
                use_ahsm=use_ahsm,
                robust_frequency=robust_frequency,
                **kwargs
            )
            for i in range(depth)])

        self.upsample = upsample(dim=dim, norm_layer=norm_layer) if upsample is not None else None

    def forward(self, x, previous_state=None):
        if self.upsample:
            x = self.upsample(x)
        if self.use_psfm:
            stage_weight, state = self.psfm(x, previous_state)
        else:
            stage_weight = x.new_ones((x.shape[0], 1, 1, 1))
            state = None
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, stage_weight)
            else:
                x = blk(x, stage_weight)
        return x, state


class SS2D(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=3,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        dropout=0.,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs
        
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.forward_core = self.forward_corev0
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn
        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), 
                             torch.transpose(x, 2, 3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        out_y = self.selective_scan(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), 2, 3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), 2, 3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, 1, 2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout:
            out = self.dropout(out)
        return out


class VSSM(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, num_classes=1, depths=[2, 2, 9, 2], depths_decoder=[2, 9, 2, 2],
                 dims=[96, 192, 384, 768], dims_decoder=[768, 384, 192, 96], d_state=16, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, state_dim=16,
                 use_ahsm=True, use_psfm=True, robust_frequency=False,
                 **kwargs):
        super().__init__()
        use_ahsm = kwargs.pop("use_af_vss", use_ahsm)
        use_psfm = kwargs.pop("use_pfsr", use_psfm)
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = dims[0]
        self.dims = dims

        self.patch_embed = PatchEmbed2D(patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        # 编码器：各阶段均配置连续软门控 VSSLayer
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                state_dim=state_dim,
                use_ahsm=use_ahsm,
                use_psfm=use_psfm,
                robust_frequency=robust_frequency,
            )
            self.layers.append(layer)

        # 解码器：各阶段同样具备频带连续感知能力
        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = VSSLayer_up(
                dim=dims_decoder[i_layer],
                depth=depths_decoder[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop_path=dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])],
                norm_layer=norm_layer,
                upsample=PatchExpand2D if (i_layer != 0) else None,
                use_checkpoint=use_checkpoint,
                state_dim=state_dim,
                use_ahsm=use_ahsm,
                use_psfm=use_psfm,
                robust_frequency=robust_frequency,
            )
            self.layers_up.append(layer)

        self.final_up = Final_PatchExpand2D(dim=dims_decoder[-1], dim_scale=4, norm_layer=norm_layer)
        self.final_conv = nn.Conv2d(dims_decoder[-1]//4, num_classes, 1)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        skip_list = []
        frequency_states = []
        frequency_state = None
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        for layer in self.layers:
            skip_list.append(x)
            x, frequency_state = layer(x, frequency_state)
            frequency_states.append(frequency_state)
        self.encoder_frequency_states = frequency_states
        return x, skip_list
    
    def forward_features_up(self, x, skip_list, frequency_states=None):
        if frequency_states is None:
            frequency_states = getattr(self, "encoder_frequency_states", None)
        frequency_state = frequency_states[-1] if frequency_states else None
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x, frequency_state = layer_up(x, frequency_state)
            else:
                # The skip is fused before PatchExpand. Therefore the
                # decoder input must match the encoder feature that has the
                # same pre-upsampling resolution and channel count.
                skip = skip_list[-inx]
                x, frequency_state = layer_up(x + skip, frequency_state)
        return x
    
    def forward_final(self, x):
        x = self.final_up(x)
        x = x.permute(0,3,1,2)
        x = self.final_conv(x)
        return x

    def forward(self, x):
        x, skip_list = self.forward_features(x)
        x = self.forward_features_up(x, skip_list)
        x = self.forward_final(x)
        return x

# Keep previous class names available for existing scripts and checkpoints.
Ada_DPI = AHSM
StageFrequencyStateRouter = PSFM
SoftSpectralVSSBlock = SS_VSS

__all__ = ['VSSM', 'SS_VSS', 'AHSM', 'PSFM', 'StageSpectralGate', 'VSSLayer', 'VSSLayer_up',
           'PatchEmbed2D', 'PatchMerging2D', 'PatchExpand2D', 'Final_PatchExpand2D', 'SS2D',
           'SoftSpectralVSSBlock', 'StageFrequencyStateRouter', 'Ada_DPI']
