import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from .vmamba import VSSM

class ResidualCrossAttention(nn.Module):
    """用于跳跃特征逐层平滑校准的轻量模块"""
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim)
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.gamma * self.conv(x)


class BFSF(nn.Module):
    """
    Bidirectional Frequency-Semantic Fusion Bridge (BFSF).

    Boundary evidence gates top-down semantic feedback at the two deeper
    fusion scales, while shallow high-frequency evidence is sent bottom-up.
    The bridge uses parameter-free local frequency statistics and removes the
    repeated per-scale refinement blocks used by the previous DFA bridge.
    """
    def __init__(
        self,
        dims=[96, 192, 384, 768],
        robust_route=False,
        use_top_down=True,
        use_bottom_up=True,
    ):
        super().__init__()
        self.dims = dims
        self.robust_route = robust_route
        self.use_top_down = use_top_down
        self.use_bottom_up = use_bottom_up

        # Top-down semantic projections (S4 -> S3 -> S2).
        self.td_proj4_3 = nn.Sequential(
            nn.Conv2d(dims[3], dims[2], 1, bias=False),
            nn.BatchNorm2d(dims[2]),
        )
        self.td_proj3_2 = nn.Sequential(
            nn.Conv2d(dims[2], dims[1], 1, bias=False),
            nn.BatchNorm2d(dims[1]),
        )

        # Bottom-up high-frequency projections.
        self.bu_proj1_2 = nn.Sequential(
            nn.Conv2d(dims[0], dims[1], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[1]),
        )
        self.bu_proj2_3 = nn.Sequential(
            nn.Conv2d(dims[1], dims[2], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims[2]),
        )

        self.weight_td = nn.Parameter(torch.ones(2) * 0.1)
        self.weight_bu = nn.Parameter(torch.ones(2) * 0.1)
        self.edge_mix = nn.Parameter(torch.ones(2) * 0.5)
        self.semantic_mix = nn.Parameter(torch.ones(2) * 0.5)
        self.state_mix = nn.Parameter(torch.ones(2) * 0.25)

    @staticmethod
    def _highpass(x):
        blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        return x - blur

    @staticmethod
    def _edge_energy(x):
        dx = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        dy = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        dx = F.pad(dx, (0, 0, 0, 1))
        dy = F.pad(dy, (0, 1, 0, 0))
        energy = (dx + dy).mean(dim=1, keepdim=True)
        normalizer = energy.mean(dim=(2, 3), keepdim=True) + 1e-6
        return energy / normalizer

    @staticmethod
    def _semantic_energy(x):
        energy = torch.mean(torch.abs(x), dim=1, keepdim=True)
        normalizer = energy.mean(dim=(2, 3), keepdim=True) + 1e-6
        return energy / normalizer

    @staticmethod
    def _state_scalar(state):
        if state is None:
            return None
        return torch.sigmoid(state.mean(dim=1)).view(-1, 1, 1, 1)

    def _route(self, edge_map, semantic_map, state, index):
        route = (
            self.edge_mix[index] * edge_map
            + self.semantic_mix[index] * semantic_map
        )
        state_scalar = self._state_scalar(state)
        if state_scalar is not None:
            route = route + self.state_mix[index] * state_scalar
        route = torch.sigmoid(route)
        if self.robust_route:
            # Suppress feedback where high-frequency response and semantic
            # response disagree, while retaining a non-zero residual path.
            agreement = 1.0 - torch.abs(edge_map - semantic_map) / (
                edge_map + semantic_map + 1e-6
            )
            agreement = agreement.clamp(0.0, 1.0)
            route = route * (0.5 + 0.5 * agreement)
        return route

    def forward(self, *feature_maps, frequency_states=None):
        if len(feature_maps) != 4:
            raise ValueError("BFSF expects four feature maps.")

        s1, s2, s3, s4 = [
            feat.permute(0, 3, 1, 2).contiguous()
            for feat in feature_maps
        ]

        edge2 = self._edge_energy(s2)
        edge3 = self._edge_energy(s3)

        if frequency_states is None:
            states_s2, states_s3 = None, None
        elif len(frequency_states) == 2:
            # The active bridge routes use encoder states S2 and S3 only.
            states_s2, states_s3 = frequency_states
        elif len(frequency_states) == 4:
            # Backward-compatible input: explicitly discard the unused S1/S4 states.
            states_s2, states_s3 = frequency_states[1], frequency_states[2]
        else:
            raise ValueError("BFSF expects two active stage states (S2, S3).")

        if self.use_top_down:
            # Top-down semantic feedback is activated by local boundary
            # evidence.
            p4 = F.interpolate(
                self.td_proj4_3(s4),
                size=s3.shape[2:],
                mode='bilinear',
                align_corners=False,
            )
            route3 = self._route(
                edge3,
                self._semantic_energy(p4),
                states_s3,
                0,
            )
            s3_td = s3 + self.weight_td[0] * route3 * p4

            p3 = F.interpolate(
                self.td_proj3_2(s3_td),
                size=s2.shape[2:],
                mode='bilinear',
                align_corners=False,
                )
            route2 = self._route(
                edge2,
                self._semantic_energy(p3),
                states_s2,
                1,
            )
            s2_td = s2 + self.weight_td[1] * route2 * p3
        else:
            s2_td, s3_td = s2, s3

        if self.use_bottom_up:
            # Bottom-up high-frequency feedback uses high-pass residual features.
            high1 = self._highpass(s1)
            high2 = self._highpass(s2)
            bu12 = self.bu_proj1_2(high1)
            bu23 = self.bu_proj2_3(high2)

            bu_route2 = self._route(
                self._edge_energy(s2),
                self._semantic_energy(bu12),
                states_s2,
                1,
            )
            bu_route3 = self._route(
                self._edge_energy(s3),
                self._semantic_energy(bu23),
                states_s3,
                0,
            )

            s2_out = s2_td + self.weight_bu[0] * bu_route2 * bu12
            s3_out = s3_td + self.weight_bu[1] * bu_route3 * bu23
        else:
            s2_out, s3_out = s2_td, s3_td

        # S1 remains the source of the bottom-up high-frequency path, but its
        # top-down-refined output is not constructed or routed to the decoder.
        out_skips = [s1, s2_out, s3_out, s4]

        return [
            feat.permute(0, 2, 3, 1).contiguous()
            for feat in out_skips
        ]


# Keep previous class names available for existing scripts.
FrequencySemanticFeedbackBridge = BFSF
BFSF_Bridge = BFSF
DFA_Bridge = BFSF


class WMSM(nn.Module):
    def __init__(self, 
                 input_channels=3, 
                 num_classes=1,
                 depths=[2, 2, 9, 2],
                 depths_decoder=[2, 9, 2, 2],
                 dims=[96, 192, 384, 768],
                 dims_decoder=[768, 384, 192, 96],
                 d_state=16,
                 drop_path_rate=0.2,
                 load_ckpt_path=None,
                 use_bfsf=True,
                 use_attention_bridge=None,
                 frequency_state_dim=16,
                 ablation=None,
                 robust_frequency=False,
                 **kwargs):
        super().__init__()
        ablation = ablation or os.environ.get("WMSM_ABLATION", "full")
        robust_frequency = robust_frequency or (
            os.environ.get("WMSM_VARIANT", "").lower() == "robust"
        )
        ablation = ablation.lower()
        if use_attention_bridge is not None:
            use_bfsf = use_attention_bridge
        robust_frequency = robust_frequency or ablation == "robust"
        if ablation in ("baseline", "base"):
            use_ahsm, use_psfm, bfsf_enabled = False, False, False
        elif ablation in ("no_ahsm", "no_af"):
            use_ahsm, use_psfm, bfsf_enabled = False, True, True
        elif ablation in ("no_psfm", "no_pfsr"):
            use_ahsm, use_psfm, bfsf_enabled = True, False, True
        elif ablation == "no_bfsf":
            use_ahsm, use_psfm, bfsf_enabled = True, True, False
        elif ablation == "no_td":
            use_ahsm, use_psfm, bfsf_enabled = True, True, True
        elif ablation == "no_bu":
            use_ahsm, use_psfm, bfsf_enabled = True, True, True
        elif ablation in ("ahsm_only", "af_only", "af"):
            use_ahsm, use_psfm, bfsf_enabled = True, False, False
        elif ablation in ("psfm_only", "pfsr_only", "pfsr"):
            use_ahsm, use_psfm, bfsf_enabled = False, True, False
        elif ablation in ("full", "robust"):
            use_ahsm, use_psfm, bfsf_enabled = True, True, True
        else:
            raise ValueError(
                "Unknown WMSM_ABLATION. Use baseline, full, no_ahsm, no_psfm, "
                "no_bfsf, no_td, no_bu, ahsm_only, or psfm_only."
            )

        self.ablation = ablation
        self.robust_frequency = robust_frequency
        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes
        self.use_bfsf = use_bfsf and bfsf_enabled
        self.use_attention_bridge = self.use_bfsf
        self.use_ahsm = use_ahsm
        self.use_psfm = use_psfm

        self.vssm = VSSM(
            patch_size=4,
            in_chans=input_channels,
            num_classes=num_classes,
            depths=depths,
            depths_decoder=depths_decoder,
            dims=dims,
            dims_decoder=dims_decoder,
            d_state=d_state,
            drop_path_rate=drop_path_rate,
            norm_layer=nn.LayerNorm,
            patch_norm=True,
            use_checkpoint=False,
            state_dim=frequency_state_dim,
            use_ahsm=use_ahsm,
            use_psfm=use_psfm,
            robust_frequency=robust_frequency,
        )
        
        if self.use_bfsf:
            self.bfsf = BFSF(
                dims=dims,
                robust_route=robust_frequency,
                use_top_down=ablation != "no_td",
                use_bottom_up=ablation != "no_bu",
            )
        print(
            "[WMSM] ablation={}, variant={}, AHSM={}, PSFM={}, BFSF={}, "
            "robust_frequency={}".format(
                ablation,
                "robust" if robust_frequency else "baseline",
                use_ahsm,
                use_psfm,
                self.use_bfsf,
                robust_frequency,
            )
        )

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        encoder_final_feat, raw_skip_list = self.vssm.forward_features(x)
        frequency_states = getattr(self.vssm, 'encoder_frequency_states', None)
        
        if self.use_bfsf:
            enhanced_skip_list = self.bfsf(
                *raw_skip_list,
                frequency_states=(frequency_states[1:3] if frequency_states is not None else None),
            )
        else:
            enhanced_skip_list = raw_skip_list
        
        decoder_feat = self.vssm.forward_features_up(encoder_final_feat, enhanced_skip_list)
        final_out = self.vssm.forward_final(decoder_feat)
        return torch.sigmoid(final_out) if self.num_classes == 1 else final_out

    def load_from(self):
        if self.load_ckpt_path is None:
            return
        try:
            checkpoint = torch.load(self.load_ckpt_path, map_location='cpu')
            pretrained_dict = checkpoint.get('model', checkpoint)
            model_dict = self.vssm.state_dict()
            
            encoder_keys = [k for k in pretrained_dict.keys() if 'layers.' in k or 'patch_embed.' in k]
            encoder_dict = {
                k: v for k, v in pretrained_dict.items()
                if k in model_dict and k in encoder_keys
                and hasattr(v, "shape") and v.shape == model_dict[k].shape
            }
            model_dict.update(encoder_dict)
            
            decoder_dict = {}
            for k, v in pretrained_dict.items():
                if 'layers.' in k:
                    layer_idx = int(k.split('.')[1])
                    mapped_idx = 3 - layer_idx
                    mapped_k = k.replace(f'layers.{layer_idx}', f'layers_up.{mapped_idx}')
                    if mapped_k in model_dict and hasattr(v, "shape") and v.shape == model_dict[mapped_k].shape:
                        decoder_dict[mapped_k] = v
            model_dict.update(decoder_dict)
            self.vssm.load_state_dict(model_dict, strict=False)
            print("Successfully loaded pre-trained VMamba weights.")
        except Exception as e:
            print(f"Warning: load pretrain weight failed ({e}), training from scratch.")

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Translate legacy module paths so existing checkpoints remain loadable."""
        renamed = (
            ("ada_dpi.", "ahsm."),
            ("frequency_router.", "psfm."),
            ("attention_bridge.", "bfsf."),
        )
        translated = state_dict.copy()
        for old_key in list(translated):
            new_key = old_key
            for old_name, new_name in renamed:
                new_key = new_key.replace(old_name, new_name)
            if new_key != old_key:
                translated.setdefault(new_key, translated[old_key])
                del translated[old_key]
        # The former S2 -> S1 feedback branch produced an unused output.
        # Drop its obsolete projection weights and trim its route scalars while
        # retaining the S3/S2 entries used by the current BFSF.
        for old_key in list(translated):
            if old_key.startswith("bfsf.td_proj2_1."):
                del translated[old_key]
                continue
            if old_key in {
                "bfsf.weight_td",
                "bfsf.edge_mix",
                "bfsf.semantic_mix",
                "bfsf.state_mix",
            }:
                value = translated[old_key]
                if getattr(value, "ndim", 0) == 1 and value.shape[0] == 3:
                    translated[old_key] = value[:2]
        if hasattr(state_dict, "_metadata"):
            metadata_renames = (
                ("ada_dpi", "ahsm"),
                ("frequency_router", "psfm"),
                ("attention_bridge", "bfsf"),
            )
            translated._metadata = state_dict._metadata.copy()
            for old_path in list(translated._metadata):
                new_path = old_path
                for old_name, new_name in metadata_renames:
                    new_path = new_path.replace(old_name, new_name)
                if new_path == "bfsf.td_proj2_1":
                    del translated._metadata[old_path]
                    continue
                if new_path != old_path:
                    translated._metadata.setdefault(new_path, translated._metadata[old_path])
                    del translated._metadata[old_path]
        return super().load_state_dict(translated, *args, **kwargs)
