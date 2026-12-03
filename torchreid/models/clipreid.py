import copy
import os
import sys
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from diffusers import AutoencoderKL
from timm.models.layers import DropPath, trunc_normal_

from torchreid.models.clip.transformer import get_2d_sincos_pos_embed_rectangular
from torchreid.utils.constants import *
from .clip import clip
from .clip.model import Transformer
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()

# Ensure project root is in sys.path for DiT import
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_current_dir))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from DiT.models import DiT_XL_2


class BNClassifier(nn.Module):
    # Source: https://github.com/upgirlnana/Pytorch-Person-REID-Baseline-Bag-of-Tricks
    def __init__(self, in_dim, class_num):
        super(BNClassifier, self).__init__()
        self.in_dim = in_dim
        self.class_num = class_num

        self.bn = nn.BatchNorm1d(self.in_dim)
        self.bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(self.in_dim, self.class_num, bias=False)
        self._init_params()

    def forward(self, x):
        feature = self.bn(x)
        cls_score = self.classifier(feature)
        return feature, cls_score

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


########################################
#            Pooling heads             #
########################################

def init_part_attention_pooling_head(normalization, pooling, dim_reduce_output):
    if pooling == 'gap':
        return GlobalAveragePoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gmp':
        return GlobalMaxPoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gwap':
        return GlobalWeightedAveragePoolingHead(dim_reduce_output, normalization)
    else:
        raise ValueError(f'pooling type {pooling} not supported')


class GlobalMaskWeightedPoolingHead(nn.Module):
    def __init__(self, depth, normalization='identity'):
        super().__init__()
        if normalization == 'identity':
            self.normalization = nn.Identity()
        elif normalization == 'batch_norm_3d':
            self.normalization = nn.BatchNorm3d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_2d':
            self.normalization = nn.BatchNorm2d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_1d':
            self.normalization = nn.BatchNorm1d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        else:
            raise ValueError(f'normalization type {normalization} not supported')

    def forward(self, features, part_masks):
        part_masks = torch.unsqueeze(part_masks, 2)
        features = torch.unsqueeze(features, 1)
        parts_features = torch.mul(part_masks, features)

        N, M, _, _, _ = parts_features.size()
        parts_features = parts_features.flatten(0, 1)
        parts_features = self.normalization(parts_features)
        parts_features = self.global_pooling(parts_features)
        return parts_features.view(N, M, -1)

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class GlobalMaxPoolingHead(GlobalMaskWeightedPoolingHead):
    global_pooling = nn.AdaptiveMaxPool2d((1, 1))


class GlobalAveragePoolingHead(GlobalMaskWeightedPoolingHead):
    global_pooling = nn.AdaptiveAvgPool2d((1, 1))


class GlobalWeightedAveragePoolingHead(GlobalMaskWeightedPoolingHead):
    def forward(self, features, part_masks):
        part_masks = torch.unsqueeze(part_masks, 2)
        features = torch.unsqueeze(features, 1)
        parts_features = torch.mul(part_masks, features)

        N, M, _, _, _ = parts_features.size()
        parts_features = parts_features.flatten(0, 1)
        parts_features = self.normalization(parts_features)
        parts_features = torch.sum(parts_features, dim=(-2, -1))
        part_masks_sum = torch.sum(part_masks.flatten(0, 1), dim=(-2, -1)).clamp(min=1e-6)
        return torch.div(parts_features, part_masks_sum).view(N, M, -1)


class PromptEncoderWithoutPositionemb(nn.Module):
    def __init__(
        self,
        prompt_num=17,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=1,
        embed_dim=1024,
        pretrained=None,
        **kwargs,
    ):
        super().__init__()
        self.pretrained = pretrained
        self.prompt_num = prompt_num
        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=None,
        )
        self.embed_dim = embed_dim
        self.ln_final = nn.LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

    def init_weights(self, pretrained=None):
        return None

    def forward(self, prompt_emb):
        B, K, _ = prompt_emb.shape
        x = prompt_emb.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        return x.reshape(B, K, self.embed_dim)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x, mem):
        q = k = v = self.norm1(x)
        x = x + self.self_attn(q, k, v)[0]
        q = self.norm2(x)
        x = x + self.cross_attn(q, mem, mem)[0]
        x = x + self.dropout(self.mlp(self.norm3(x)))
        return x


class ContextDecoder(nn.Module):
    def __init__(
        self,
        transformer_width=256,
        transformer_heads=4,
        transformer_layers=6,
        visual_dim=1024,
        dropout=0.1,
        **kwargs,
    ):
        super().__init__()
        self.memory_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
            nn.LayerNorm(transformer_width),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, transformer_width),
        )
        self.decoder = nn.ModuleList([
            TransformerDecoderLayer(transformer_width, transformer_heads, dropout)
            for _ in range(transformer_layers)
        ])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(transformer_width),
            nn.Linear(transformer_width, visual_dim),
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, text, visual):
        visual = self.memory_proj(visual)
        x = self.text_proj(text)
        for layer in self.decoder:
            x = layer(x, visual)
        return self.out_proj(x)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # Extract features from the EOT token
        x = x[
            torch.arange(x.shape[0], device=x.device),
            tokenized_prompts.argmax(dim=-1).to(x.device),
        ] @ self.text_projection
        return x


class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num=0, view_num=0, cfg=None):
        super(build_transformer, self).__init__()
        self.model_cfg = cfg.model.bpbreid
        self.model_name = cfg.model.bpbreid.backbone
        self.parts_num = self.model_cfg.masks.parts_num
        self.num_classes = num_classes
        self.upsample = self.model_cfg.upsample
        self.shared_parts_id_classifier = self.model_cfg.shared_parts_id_classifier
        self.training_binary_visibility_score = self.model_cfg.training_binary_visibility_score
        self.testing_binary_visibility_score = self.model_cfg.testing_binary_visibility_score

        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024

        self.sie_coe = cfg.model.bpbreid.SIE_COE
        if self.model_name == 'ViT-B-16' and cfg.model.bpbreid.SIE_CAMERA:
            self.cam_num = camera_num
            self.view_num = view_num
            if camera_num > 1 and view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num * view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=0.02)
            elif camera_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=0.02)
            elif view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=0.02)

        self.prompt_encoder = PromptEncoderWithoutPositionemb(
            prompt_num=self.parts_num + 1,
            transformer_width=512,
            transformer_heads=8,
            transformer_layers=1,
            embed_dim=512,
        )

        # Pooling layers
        self.dim_reduce_output = 512
        self.global_pooling_head = nn.AdaptiveAvgPool2d(1)
        self.foreground_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.background_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.parts_attention_pooling_head = init_part_attention_pooling_head(
            self.model_cfg.normalization, self.model_cfg.pooling, self.dim_reduce_output
        )

        # Identity classifiers
        self.global_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.background_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.foreground_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.concat_parts_identity_classifier = BNClassifier(
            self.parts_num * self.dim_reduce_output, self.num_classes
        )
        if self.shared_parts_id_classifier:
            self.parts_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        else:
            self.parts_identity_classifier = nn.ModuleList([
                BNClassifier(self.dim_reduce_output, self.num_classes)
                for _ in range(self.parts_num)
            ])

        # Post-pooling dimension reduction layers
        spatial_feature_size = 768
        self.global_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.foreground_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.background_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.parts_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)

        self.h_resolution = int((cfg.data.height - 16) // cfg.model.bpbreid.stride_size[0] + 1)
        self.w_resolution = int((cfg.data.width - 16) // cfg.model.bpbreid.stride_size[1] + 1)
        self.vision_stride_size = cfg.model.bpbreid.stride_size

        clip_model = load_clip_to_cpu(
            cfg, self.model_name, self.h_resolution, self.w_resolution,
            self.vision_stride_size, self.num_classes,
        )
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual
        self.pose_prompt_learner = PromptLearnerPose(cfg, clip_model)
        self.text_encoder = TextEncoder(clip_model)
        scale = 768 ** -0.5
        self.visual_projector = nn.Parameter(scale * torch.randn(768, 768))

        # Diff-Feat branch initialization
        diff_cfg = cfg.model.bpbreid.diff_feat
        self.enable_diff_feat = getattr(diff_cfg, 'enable', False)
        self.use_shortcut_fused = getattr(diff_cfg, 'use_shortcut_fused', False)
        self.use_dynamic_prompt = getattr(diff_cfg, 'use_dynamic_prompt', False)
        self._pure_dit_parts = getattr(diff_cfg, 'pure_dit_parts', False)
        self.use_separate_classifier = getattr(diff_cfg, 'use_separate_classifier', False)
        print(f"[Diff-Feat] Enabled: {self.enable_diff_feat}")

        if self.enable_diff_feat:
            sd_vae_ckpt_path = getattr(diff_cfg, 'vae_path', 'sd-vae-ft-mse')
            print(f"[Diff-Feat] Loading VAE from: {sd_vae_ckpt_path}")
            self.vae = AutoencoderKL.from_pretrained(sd_vae_ckpt_path)
            self.vae.eval()
            self.vae.to(torch.float16)
            for param in self.vae.parameters():
                param.requires_grad = False
            self.vae.enable_slicing()

            latent_h = cfg.data.height // 8
            latent_w = cfg.data.width // 8
            self.dit_encoder = DiT_XL_2(input_size=32)

            ckpt_path = getattr(diff_cfg, 'dit_ckpt_path', 'DiT/pre_train/DiT-XL-2-256x256.pt')
            if not os.path.exists(ckpt_path) and os.path.exists('DiT-XL-2-256x256.pt'):
                ckpt_path = 'DiT-XL-2-256x256.pt'

            if os.path.exists(ckpt_path):
                print(f"[Diff-Feat] Loading DiT weights from: {ckpt_path}")
                state_dict = torch.load(ckpt_path, map_location="cpu")
                if "ema" in state_dict:
                    state_dict = state_dict["ema"]
                elif "model" in state_dict:
                    state_dict = state_dict["model"]
                self.dit_encoder.load_state_dict(state_dict, strict=False)
            else:
                print(f"[Diff-Feat] Warning: DiT checkpoint not found at {ckpt_path}; using random init.")

            # Adapt PatchEmbed for rectangular resolution and truncate unused blocks
            self.grid_h = latent_h // 2
            self.grid_w = latent_w // 2
            num_patches = self.grid_h * self.grid_w

            self.dit_encoder.x_embedder.img_size = (latent_h, latent_w)
            self.dit_encoder.x_embedder.grid_size = (self.grid_h, self.grid_w)
            self.dit_encoder.x_embedder.num_patches = num_patches
            self.dit_encoder.unpatchify = lambda x: x

            self.layer_index = diff_cfg.layer_index
            self.dit_encoder.blocks = self.dit_encoder.blocks[: self.layer_index + 1]

            # Selective PEFT unfreezing; cast frozen weights to FP16
            self.dit_encoder.eval()
            self.unfreeze_last_Nlayer = min(
                getattr(diff_cfg, 'unfreeze_last_Nlayer', 0), self.layer_index + 1
            )
            unfreeze_start_idx = (self.layer_index + 1) - self.unfreeze_last_Nlayer

            for name, param in self.dit_encoder.named_parameters():
                is_trainable = False
                if "blocks." in name:
                    block_idx = int(name.split("blocks.")[1].split(".")[0])
                    if block_idx >= unfreeze_start_idx:
                        is_trainable = True
                elif "adaLN_modulation" in name or "norm" in name:
                    is_trainable = True
                elif "proj" in name:
                    is_trainable = True
                elif "pos_embed" in name or "x_embedder" in name:
                    is_trainable = True

                param.requires_grad = is_trainable
                if not is_trainable:
                    param.data = param.data.half()

            if self.unfreeze_last_Nlayer > 0:
                self.dit_encoder.blocks[-self.unfreeze_last_Nlayer:].train()

            # Replace square pos_embed with rectangular 2D sin-cos pos_embed
            self.dit_encoder.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, 1152), requires_grad=True
            )
            pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))

            self.dit_proj_768 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 768, bias=False))
            self.dit_proj_512 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 512, bias=False))
            trunc_normal_(self.dit_proj_768[1].weight, std=0.02)
            trunc_normal_(self.dit_proj_512[1].weight, std=0.02)

            self.t_diff = diff_cfg.timestep
            betas = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float64)
            alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
            self.alpha_t = torch.sqrt(alphas_cumprod[self.t_diff]).float().item()
            self.sigma_t = torch.sqrt(1.0 - alphas_cumprod[self.t_diff]).float().item()

            if self.use_separate_classifier:
                self.dit_global_classifier = BNClassifier(512, self.num_classes)
                self.dit_background_classifier = BNClassifier(512, self.num_classes)
                self.dit_foreground_classifier = BNClassifier(512, self.num_classes)
                self.dit_concat_parts_classifier = BNClassifier(self.parts_num * 512, self.num_classes)
                if self.shared_parts_id_classifier:
                    self.dit_parts_classifier = BNClassifier(512, self.num_classes)
                else:
                    self.dit_parts_classifier = nn.ModuleList([
                        BNClassifier(512, self.num_classes) for _ in range(self.parts_num)
                    ])

            self.dit_context_decoder = ContextDecoder(
                transformer_width=256, transformer_heads=4, transformer_layers=1,
                visual_dim=512, dropout=0.1,
            )
            self.gamma_parts = nn.Parameter(torch.zeros(1))

            self.fusion_attn_768 = nn.MultiheadAttention(embed_dim=768, num_heads=8, batch_first=True)
            self.fusion_attn_512 = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
            self.fusion_attn_global = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
            self.gamma_768 = nn.Parameter(torch.zeros(1))
            self.gamma_512 = nn.Parameter(torch.zeros(1))
            self.gamma_global = nn.Parameter(torch.zeros(1))

            self.deep_fusion_net = CascadedBiFusionNetwork(
                num_layers=diff_cfg.shortcut_num_layers,
                embed_dim=512,
                strategy_a_alt=diff_cfg.shortcut_strategy_a_alt,
                strategy_b_drop=diff_cfg.shortcut_strategy_b_drop,
                strategy_c_late=diff_cfg.shortcut_strategy_c_late,
                expand_ratio=diff_cfg.shortcut_expand_ratio,
            )
            self.deep_fusion_net_768 = CascadedBiFusionNetwork(
                num_layers=diff_cfg.shortcut_num_layers,
                embed_dim=768,
                strategy_a_alt=diff_cfg.shortcut_strategy_a_alt,
                strategy_b_drop=diff_cfg.shortcut_strategy_b_drop,
                strategy_c_late=diff_cfg.shortcut_strategy_c_late,
                expand_ratio=diff_cfg.shortcut_expand_ratio,
            )

        # Part visibility scorer (IAI)
        iai_in_dim = 1024 if (self.enable_diff_feat and self.use_separate_classifier) else 512
        self.IAI = nn.ModuleList([nn.Linear(iai_in_dim, 1) for _ in range(self.parts_num)])
        for m in self.IAI:
            nn.init.normal_(m.weight, std=0.001)
            nn.init.constant_(m.bias, 0)

        self.use_fused_for_context = getattr(diff_cfg, 'use_fused_for_context', False)
        self.use_fused_for_pooling = getattr(diff_cfg, 'use_fused_for_pooling', False)
        self.use_fused_for_mask = getattr(diff_cfg, 'use_fused_for_mask', True)

        # Variational feature compensator (SC-VFC) & cross-graph matcher
        self.vae_compensator = MaskedFeatureCompensator(
            embed_dim=512,
            latent_dim=128,
            num_heads=8,
            num_layers=2,
            dropout=0.1,
            tau=0.07,
            free_bits=0.0005,
        )
        self.crossgraph_compensator = CrossGraphMatchingCompensator(
            embed_dim=self.dim_reduce_output,
            num_heads=8,
            num_layers=2,
            parts_num=self.parts_num,
        )
        self.if_parts_symmetric_vae = getattr(self.model_cfg, 'parts_symmetric_vae', False)
        self.if_parts_cross_compensator = getattr(self.model_cfg, 'parts_cross_compensator', False)
        self.use_memory_prompt = getattr(self.model_cfg, 'use_memory_prompt', False)
        self.UNIFY_VAE_TARGET = getattr(self.model_cfg, 'unify_vae_target', False)
        self.USE_PURE_AUXILIARY = getattr(self.model_cfg, 'use_pure_auxiliary', False)

        # Uncertainty gating network
        self.uncertainty_estimator = nn.Sequential(
            nn.Linear(self.dim_reduce_output * 2, self.dim_reduce_output // 2),
            nn.LayerNorm(self.dim_reduce_output // 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim_reduce_output // 2, 1),
            nn.Sigmoid(),
        )

        # Architecture switch: Text-Driven Proxy Pooling vs. baseline ContextDecoder
        self.use_part_proxy = cfg.model.bpbreid.use_part_proxy
        if self.use_part_proxy:
            print("[Architecture] Using Text-Driven Proxy Pooling")
            self.text_to_vision_proj = nn.Linear(512, 768)
            proxy_decoder_layer = ProxyTransformerDecoderLayer(
                d_model=768, nhead=8, dim_feedforward=2048, dropout=0.1
            )
            self.proxy_decoder = ProxyTransformerDecoder(proxy_decoder_layer, num_layers=2)
        else:
            print("[Architecture] Using Baseline ContextDecoder")
            self.context_decoder = ContextDecoder(
                transformer_width=256, transformer_heads=4, transformer_layers=3,
                visual_dim=512, dropout=0.1,
            )

        self.use_part_proxy_attn_only = getattr(self.model_cfg, 'use_part_proxy_attn_only', False)
        self.vae_recon_weight = cfg.loss.get('vae_recon_weight', 0.0) if hasattr(cfg, 'loss') else 0.0
        self.vae_kl_weight = cfg.loss.get('vae_kl_weight', 0.0) if hasattr(cfg, 'loss') else 0.0

        self.use_adaptive_soft_gate = bool(getattr(self.model_cfg, "use_adaptive_soft_gate", False))
        self.gate_abs_ceil = float(getattr(self.model_cfg, "gate_abs_ceil", 0.55))
        self.gate_max_alpha = float(getattr(self.model_cfg, "gate_max_alpha", 0.5))
        self.raw_branch_drop_prob = float(getattr(self.model_cfg, "raw_branch_drop_prob", 0.15))
        self.gate_active = True

        if self.use_adaptive_soft_gate:
            self.gate_tau_rel = nn.Parameter(torch.tensor(-0.8))
            self.gate_temp = nn.Parameter(torch.tensor(0.2))

        self.pmfc_replace_mode = str(getattr(self.model_cfg, "pmfc_replace_mode", "off")).strip().lower()
        self.use_vae_text_prior = bool(getattr(self.model_cfg, 'use_vae_text_prior', True))
        vae_pretrain_cfg = str(getattr(self.model_cfg, "vae_pretrain_ckpt", "off"))
        self.vae_compensator.load_pretrained(explicit_path=vae_pretrain_cfg, strict=False)

    def forward(
        self,
        x,
        get_image=False,
        cam_label=None,
        view_label=None,
        external_parts_masks=None,
        pids=None,
        memory_bank=None,
        part_memory_bank=None,
    ):
        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            img_feature_last = F.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1)
            img_feature = F.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            if hasattr(self, 'sie_embed'):
                if cam_label is not None and view_label is not None and self.cam_num > 0 and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label * self.view_num + view_label]
                elif cam_label is not None and self.cam_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label]
                elif view_label is not None and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[view_label]
                else:
                    cv_embed = None
                if cv_embed is not None:
                    cv_embed = cv_embed.squeeze(1)
            else:
                cv_embed = None

            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed)
            spatial_features = (image_features @ self.visual_projector)[:, 1:, :]
            spatial_image_features_proj = image_features_proj[:, 1:, :]
            N, _, _ = spatial_features.shape

            pure_spatial_clip_features = spatial_features.clone()
            global_embeddings = image_features_proj[:, 0]

            # Generate pure text prompt embeddings
            pose_prompts = self.pose_prompt_learner()
            if pose_prompts.dim() == 4:
                pose_prompts = pose_prompts.squeeze(0)
            pure_prompt_embs = self.text_encoder(
                pose_prompts, self.pose_prompt_learner.tokenized_prompts
            ).unsqueeze(0).expand(N, -1, -1)
            pure_prompt_embs = self.prompt_encoder(pure_prompt_embs)

            proxy_distill_loss = torch.tensor(0.0, device=x.device)

            if getattr(self, 'use_part_proxy', False):
                prompt_embs = pure_prompt_embs
                part_text_prompts = pure_prompt_embs[:, 1:, :]  # [N, K, 512]
                decoder_kv = spatial_features.permute(1, 0, 2)
                proxy_queries = self.text_to_vision_proj(part_text_prompts).permute(1, 0, 2)  # [K, N, 768]

                proxy_features, proxy_attn = self.proxy_decoder(
                    tgt=proxy_queries, memory=decoder_kv, query_pos=proxy_queries
                )
                proxy_features = proxy_features.permute(1, 0, 2)

                raw_spatial_attn = proxy_attn.view(N, self.parts_num, self.h_resolution, self.w_resolution)
                bg_logits = torch.zeros(N, 1, self.h_resolution, self.w_resolution, device=x.device)
                compete_logits = torch.cat([bg_logits, raw_spatial_attn * 5.0], dim=1)

                pixels_parts_probabilities = F.softmax(compete_logits, dim=1)
                background_masks = pixels_parts_probabilities[:, 0]
                parts_masks = pixels_parts_probabilities[:, 1:]
                pixels_cls_scores = compete_logits

                if self.upsample:
                    upsample_pixels_cls_scores = F.interpolate(
                        pixels_cls_scores, [64, 32], mode='bilinear', align_corners=True
                    )

                if getattr(self, 'use_part_proxy_attn_only', False):
                    spatial_features_2d = spatial_features.permute(0, 2, 1).reshape(
                        N, -1, self.h_resolution, self.w_resolution
                    )
                    parts_embeddings = self.parts_attention_pooling_head(spatial_features_2d, parts_masks)
                    parts_embeddings = self.parts_after_pooling_dim_reduce(parts_embeddings)
                else:
                    parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features)

                # Visibility-aware spatial distillation
                if self.training and external_parts_masks is not None:
                    resized_masks = F.interpolate(
                        external_parts_masks.float(),
                        size=(self.h_resolution, self.w_resolution),
                        mode='bilinear',
                        align_corners=False,
                    )
                    part_maps = resized_masks.argmax(dim=1)
                    target_masks = torch.zeros(
                        N, self.parts_num, self.h_resolution, self.w_resolution, device=x.device
                    )
                    for p in range(self.parts_num):
                        target_masks[:, p] = (part_maps == (p + 1)).float()

                    target_attn = target_masks.flatten(2)
                    target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)
                    pred_log_attn = torch.log(proxy_attn.clamp(min=1e-8))
                    kl_loss = F.kl_div(pred_log_attn, target_attn, reduction='none').sum(dim=-1)
                    visible_parts = (target_attn.sum(dim=-1) > 0).float()
                    proxy_distill_loss = ((kl_loss * visible_parts).sum() / visible_parts.sum().clamp(min=1.0)) * 2.0
            else:
                prompt_embs = self.context_decoder(pure_prompt_embs, spatial_image_features_proj)
                norm_prompt_embs = prompt_embs / prompt_embs.norm(dim=-1, keepdim=True)
                norm_image_features_proj = spatial_image_features_proj / spatial_image_features_proj.norm(
                    dim=-1, keepdim=True
                )
                pixels_cls_scores = (
                    torch.matmul(norm_image_features_proj, norm_prompt_embs.permute(0, 2, 1)) * 5
                ).permute(0, 2, 1).reshape(N, self.parts_num + 1, self.h_resolution, self.w_resolution)

                if self.upsample:
                    upsample_pixels_cls_scores = F.interpolate(
                        pixels_cls_scores, [64, 32], mode='bilinear', align_corners=True
                    )

                pixels_parts_probabilities = F.softmax(pixels_cls_scores, dim=1)
                parts_masks = pixels_parts_probabilities[:, 1:]

                spatial_features_2d = spatial_features.permute(0, 2, 1).reshape(
                    N, -1, self.h_resolution, self.w_resolution
                )
                parts_embeddings = self.parts_attention_pooling_head(spatial_features_2d, parts_masks)
                parts_embeddings = self.parts_after_pooling_dim_reduce(parts_embeddings)

        spatial_features = spatial_features.permute(0, 2, 1).reshape(
            N, -1, self.h_resolution, self.w_resolution
        )
        background_masks = pixels_parts_probabilities[:, 0]
        foreground_masks = parts_masks.max(dim=1)[0]
        global_masks = torch.ones_like(foreground_masks)

        # Part visibility
        if (self.training and self.training_binary_visibility_score) or (
            not self.training and self.testing_binary_visibility_score
        ):
            pixels_parts_predictions = pixels_parts_probabilities.argmax(dim=1)
            pixels_parts_predictions_one_hot = F.one_hot(
                pixels_parts_predictions, self.parts_num + 1
            ).permute(0, 3, 1, 2)
            parts_visibility = pixels_parts_predictions_one_hot.amax(dim=(2, 3)).to(torch.bool)
        else:
            parts_visibility = pixels_parts_probabilities.amax(dim=(2, 3))

        background_visibility = parts_visibility[:, 0]
        foreground_visibility = parts_visibility.amax(dim=1)
        parts_visibility = parts_visibility[:, 1:]
        concat_parts_visibility = foreground_visibility
        global_visibility = torch.ones_like(foreground_visibility)

        # Foreground & background pooling
        pool_vis_feat = spatial_features if self.use_fused_for_pooling else pure_spatial_clip_features
        pool_vis_feat = pool_vis_feat.permute(0, 2, 1).reshape(N, -1, self.h_resolution, self.w_resolution)
        foreground_embeddings = self.foreground_attention_pooling_head(
            pool_vis_feat, foreground_masks.unsqueeze(1)
        ).flatten(1, 2)
        background_embeddings = self.background_attention_pooling_head(
            pool_vis_feat, background_masks.unsqueeze(1)
        ).flatten(1, 2)
        foreground_embeddings = self.foreground_after_pooling_dim_reduce(foreground_embeddings)
        background_embeddings = self.background_after_pooling_dim_reduce(background_embeddings)

        # Auxiliary compensation & distillation pipeline
        zero_scalar = torch.tensor(0.0, device=parts_embeddings.device, dtype=parts_embeddings.dtype)
        vae_recon_loss = zero_scalar
        vae_kl_loss = zero_scalar
        sia_loss = zero_scalar
        distill_recon_loss = zero_scalar
        _vae_feat = parts_embeddings
        vae_confidence = torch.ones_like(parts_visibility.float())

        parts_embeddings_raw = parts_embeddings
        global_features_cond = global_embeddings.detach()
        N, K, D = parts_embeddings_raw.size()

        if self.training and external_parts_masks is not None:
            part_maps = external_parts_masks.argmax(dim=1)
            soft_vis = torch.zeros(N, self.parts_num, device=x.device)
            for p in range(self.parts_num):
                soft_vis[:, p] = (part_maps == (p + 1)).any(dim=-1).any(dim=-1).float()
        else:
            soft_vis = parts_visibility.float()

        USE_PURE_AUXILIARY = getattr(self, 'USE_PURE_AUXILIARY', False)
        UNIFY_VAE_TARGET = getattr(self, 'UNIFY_VAE_TARGET', False)

        # 1. Memory retrieval
        memory_features_cond = None
        retrieved_part_features = None
        if self.use_memory_prompt and memory_bank is not None:
            if self.training and pids is not None:
                memory_features_cond = memory_bank[pids].detach()
                if part_memory_bank is not None:
                    retrieved_part_features = part_memory_bank[pids].detach()
            else:
                with torch.no_grad():
                    g_norm = F.normalize(global_features_cond, dim=-1)
                    m_norm = F.normalize(memory_bank, dim=-1)
                    sim_global = g_norm @ m_norm.T

                    if part_memory_bank is None:
                        top1_idx = sim_global.argmax(dim=1)
                        memory_features_cond = memory_bank[top1_idx].detach()
                        retrieved_part_features = None
                    else:
                        M = part_memory_bank.shape[0]
                        memory_bank_3d = part_memory_bank.view(M, K, D)
                        vis_weight = soft_vis.unsqueeze(1)
                        q_parts_norm = F.normalize(parts_embeddings_raw, p=2, dim=-1)
                        m_parts_norm = F.normalize(memory_bank_3d, p=2, dim=-1)
                        part_sims = torch.einsum('nkd,mkd->nmk', q_parts_norm, m_parts_norm)
                        sim_local = (part_sims * vis_weight).sum(dim=2) / K

                        local_weight = getattr(self.model_cfg, 'local_retrieval_weight', 0.5)
                        sim_matrix = (1.0 - local_weight) * sim_global + local_weight * sim_local
                        top1_idx = sim_matrix.argmax(dim=1)
                        memory_features_cond = memory_bank[top1_idx].detach()
                        retrieved_part_features = memory_bank_3d[top1_idx].detach()

                    if (
                        getattr(self, 'if_parts_cross_compensator', False)
                        and retrieved_part_features is not None
                    ):
                        _, matched_features = self.crossgraph_compensator(
                            parts_embeddings_raw,
                            soft_vis,
                            retrieved_part_features,
                            text_features=prompt_embs[:, 1:].detach(),
                        )
                        cat_feat = torch.cat([parts_embeddings_raw, matched_features], dim=-1)
                        learned_gate = self.uncertainty_estimator(cat_feat)
                        max_sim_score = sim_matrix[torch.arange(N), top1_idx].view(N, 1, 1)
                        heuristic_gate = torch.clamp((max_sim_score - 0.4) / 0.3, min=0.0, max=1.0)
                        final_gate = learned_gate * heuristic_gate
                        parts_embeddings = matched_features * final_gate + parts_embeddings_raw * (1.0 - final_gate)
                    else:
                        parts_embeddings = parts_embeddings_raw

        # 2. SC-VFC & CrossGraph auxiliary branches
        if USE_PURE_AUXILIARY:
            parts_embeddings = parts_embeddings_raw

        if self.if_parts_symmetric_vae:
            vae_teacher = (
                retrieved_part_features.view(N, K, D).detach()
                if (UNIFY_VAE_TARGET and self.use_memory_prompt and retrieved_part_features is not None)
                else None
            )
            text_prior_in = (
                prompt_embs[:, 1:].detach()
                if (not USE_PURE_AUXILIARY or self.use_vae_text_prior)
                else None
            )
            _vae_feat, vae_kl_loss, vae_recon_loss, sia_loss, vae_confidence = self.vae_compensator(
                parts_embeddings_raw,
                soft_vis,
                global_features_cond=global_features_cond,
                memory_features_cond=memory_features_cond,
                teacher_target=vae_teacher,
                text_prompts=text_prior_in,
                pids=pids,
            )
        else:
            vae_confidence = torch.ones_like(soft_vis)

        target_for_distill = None
        if self.if_parts_cross_compensator:
            memory_nodes = (
                retrieved_part_features.view(N, K, D)
                if (self.use_memory_prompt and retrieved_part_features is not None)
                else parts_embeddings_raw
            )
            query_nodes = parts_embeddings_raw if USE_PURE_AUXILIARY else parts_embeddings
            _, matched_features = self.crossgraph_compensator(
                query_nodes, soft_vis, memory_nodes, text_features=prompt_embs[:, 1:].detach()
            )
            target_for_distill = matched_features.detach()
        elif self.use_memory_prompt and retrieved_part_features is not None:
            target_for_distill = retrieved_part_features.view(N, K, D).detach()

        # Backward distillation on occluded parts
        if self.use_memory_prompt and target_for_distill is not None and self.training:
            occluded_mask = soft_vis < 0.5
            if occluded_mask.any():
                pred_feat = F.normalize(parts_embeddings[occluded_mask], p=2, dim=-1)
                target_feat = F.normalize(target_for_distill[occluded_mask], p=2, dim=-1)
                distill_recon_loss = (1.0 - F.cosine_similarity(pred_feat, target_feat, dim=-1)).mean()

        concat_parts_embeddings = parts_embeddings.flatten(1, 2)

        # Identity classification
        bn_global_embeddings, global_cls_score = self.global_identity_classifier(global_embeddings)
        bn_background_embeddings, background_cls_score = self.background_identity_classifier(background_embeddings)
        bn_foreground_embeddings, foreground_cls_score = self.foreground_identity_classifier(foreground_embeddings)
        bn_concat_parts_embeddings, concat_parts_cls_score = self.concat_parts_identity_classifier(concat_parts_embeddings)
        bn_parts_embeddings, parts_cls_score = self.parts_identity_classification(
            self.dim_reduce_output, N, parts_embeddings
        )

        # Part visibility weights (DAI)
        parts_visibility_dai = torch.sigmoid(
            torch.cat([item(parts_embeddings[:, i]) for i, item in enumerate(self.IAI)], dim=1)
        )
        is_vae_valid = (
            self.if_parts_symmetric_vae
            and self.vae_recon_weight > 0.0
            and self.vae_kl_weight > 0.0
        )

        if not self.training and is_vae_valid:
            parts_visibility_DAI = torch.softmax((parts_visibility_dai * vae_confidence) / 0.1, dim=1)
        else:
            parts_visibility_DAI = torch.softmax(parts_visibility_dai / 0.1, dim=1)

        # Feature replacement / adaptive soft gating
        parts_embeddings = parts_embeddings_raw
        gate_loss = torch.zeros((), device=parts_embeddings_raw.device, dtype=parts_embeddings_raw.dtype)

        env_mode = os.environ.get("PMFC_REPLACE_MODE")
        if os.environ.get("PMFC_REPLACE_FEATURE", "1") == "0":
            env_mode = "off"

        use_learned_gate = (
            self.use_adaptive_soft_gate
            and is_vae_valid
            and (getattr(self, "gate_active", True) if self.training else (env_mode is None))
        )

        if use_learned_gate:
            s = parts_visibility_dai.detach()
            mu = s.mean(dim=1, keepdim=True)
            sigma = s.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-6)
            z_score = (s - mu) / sigma

            temp = self.gate_temp.clamp(min=0.05, max=1.0)
            rel_gate = torch.sigmoid((self.gate_tau_rel.clamp(-2.0, 0.5) - z_score) / temp)
            abs_gate = torch.sigmoid((self.gate_abs_ceil - s) / 0.1)
            conf_gate = vae_confidence.detach().clamp(0.0, 1.0)

            raw_alpha = (rel_gate * abs_gate * conf_gate).clamp(1e-6, 1.0 - 1e-6)
            alpha = raw_alpha * self.gate_max_alpha

            raw_feat = parts_embeddings_raw
            if self.training and self.raw_branch_drop_prob > 0.0:
                drop_mask = (torch.rand_like(alpha) < self.raw_branch_drop_prob).unsqueeze(-1)
                raw_feat = raw_feat.masked_fill(drop_mask, 0.0)

            parts_embeddings = (1.0 - alpha.unsqueeze(-1)) * raw_feat + alpha.unsqueeze(-1) * _vae_feat

            if self.training and external_parts_masks is not None:
                gt_vis = (external_parts_masks[:, 1:].amax(dim=(2, 3)) > 0.5).float()
                with torch.cuda.amp.autocast(enabled=False):
                    gate_loss = F.binary_cross_entropy(raw_alpha.float(), (1.0 - gt_vis).float())

        elif not self.training and is_vae_valid:
            replace_mode = (env_mode if env_mode is not None else getattr(self, "pmfc_replace_mode", "off"))
            replace_mode = str(replace_mode).strip().lower()

            if replace_mode in ("off", "none", "false", "0", ""):
                parts_embeddings = parts_embeddings_raw
            elif replace_mode == "static":
                thresh = float(os.environ.get("PMFC_REPLACE_THRESH", "0.1"))
                replace_mask = (parts_visibility_dai < thresh).unsqueeze(-1)
                parts_embeddings = torch.where(replace_mask, _vae_feat, parts_embeddings_raw)
            elif replace_mode in ("adaptive_hard", "adaptive_soft"):
                s = parts_visibility_dai
                c_vae = vae_confidence
                gamma = float(os.environ.get("PMFC_ADAPT_GAMMA", "1.0"))
                tau_abs = float(os.environ.get("PMFC_ADAPT_ABS_MAX", "0.55"))
                tau_floor = float(os.environ.get("PMFC_ADAPT_FLOOR", "0.15"))
                tau_conf = float(os.environ.get("PMFC_VAE_CONF_MIN", "0.50"))

                mu = s.mean(dim=1, keepdim=True)
                sigma = s.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-6)
                iai_low = (s < tau_floor) | ((s < (mu - gamma * sigma)) & (s < tau_abs))
                valid_mask = iai_low & (c_vae > tau_conf)

                if replace_mode == "adaptive_hard":
                    parts_embeddings = torch.where(valid_mask.unsqueeze(-1), _vae_feat, parts_embeddings_raw)
                else:
                    alpha = (valid_mask.float() * c_vae).clamp(0.0, 1.0).unsqueeze(-1)
                    parts_embeddings = (1.0 - alpha) * parts_embeddings_raw + alpha * _vae_feat
            else:
                raise ValueError(f"Unknown pmfc_replace_mode: {replace_mode}")

        # Recompute BN_PARTS from the final post-replacement part embeddings at inference
        if not self.training and is_vae_valid:
            bn_parts_embeddings, parts_cls_score = self.parts_identity_classification(
                self.dim_reduce_output, N, parts_embeddings
            )

        embeddings = {
            GLOBAL: global_embeddings,
            BACKGROUND: background_embeddings,
            FOREGROUND: foreground_embeddings,
            CONCAT_PARTS: concat_parts_embeddings,
            PARTS: parts_embeddings,
            BN_GLOBAL: bn_global_embeddings,
            BN_BACKGROUND: bn_background_embeddings,
            BN_FOREGROUND: bn_foreground_embeddings,
            BN_CONCAT_PARTS: bn_concat_parts_embeddings,
            BN_PARTS: bn_parts_embeddings,
            EX_PARTS: concat_parts_embeddings,
            'vae_recon_loss': vae_recon_loss,
            'vae_kl_loss': vae_kl_loss,
            'sia_loss': sia_loss,
            'proxy_distill_loss': proxy_distill_loss,
            'gate_loss': gate_loss,
        }

        visibility_scores = {
            GLOBAL: global_visibility,
            BACKGROUND: background_visibility,
            FOREGROUND: foreground_visibility,
            CONCAT_PARTS: concat_parts_visibility,
            PARTS: parts_visibility,
            EX_PARTS: torch.cat([background_visibility.unsqueeze(1), parts_visibility], dim=1),
            DAI: parts_visibility_DAI,
        }

        id_cls_scores = {
            GLOBAL: global_cls_score,
            BACKGROUND: background_cls_score,
            FOREGROUND: foreground_cls_score,
            CONCAT_PARTS: concat_parts_cls_score,
            PARTS: parts_cls_score,
        }

        masks = {
            GLOBAL: global_masks,
            BACKGROUND: background_masks,
            FOREGROUND: foreground_masks,
            CONCAT_PARTS: foreground_masks,
            PARTS: parts_masks,
        }

        # Compose 10-channel attention scores: [background, foreground, parts...]
        bg_prob = pixels_parts_probabilities[:, 0:1]
        parts_prob = pixels_parts_probabilities[:, 1:]
        fg_prob = 1.0 - bg_prob
        attn_scores_10 = torch.cat([bg_prob, fg_prob, parts_prob], dim=1)
        attn_scores_10 = attn_scores_10 / (attn_scores_10.sum(dim=1, keepdim=True) + 1e-8)

        out_cls_scores = upsample_pixels_cls_scores if self.upsample else pixels_cls_scores
        return embeddings, visibility_scores, id_cls_scores, [attn_scores_10, out_cls_scores], spatial_features, masks

    def parts_identity_classification(self, D, N, parts_embeddings):
        if self.shared_parts_id_classifier:
            parts_embeddings = parts_embeddings.flatten(0, 1)
            bn_part_embeddings, part_cls_score = self.parts_identity_classifier(parts_embeddings)
            bn_part_embeddings = bn_part_embeddings.view([N, self.parts_num, D])
            part_cls_score = part_cls_score.view([N, self.parts_num, -1])
        else:
            scores, embeddings = [], []
            for i, classifier in enumerate(self.parts_identity_classifier):
                bn_part_embeddings, part_cls_score = classifier(parts_embeddings[:, i])
                scores.append(part_cls_score.unsqueeze(1))
                embeddings.append(bn_part_embeddings.unsqueeze(1))
            part_cls_score = torch.cat(scores, 1)
            bn_part_embeddings = torch.cat(embeddings, 1)
        return bn_part_embeddings, part_cls_score

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print(f'Loading pretrained model from {trained_path}')

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print(f'Loading pretrained model for finetuning from {model_path}')


def clipreid(num_classes, loss='part_based', pretrained=True, config=None, **kwargs):
    return build_transformer(num_classes, camera_num=kwargs['camera_num'], cfg=config)


def load_clip_to_cpu(cfg, backbone_name, h_resolution, w_resolution, vision_stride_size, num_classes):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    return clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)


class PromptLearner(nn.Module):
    def __init__(self, num_class, dtype, token_embedding):
        super().__init__()
        ctx_init = "A photo of a X X X X person.".replace("_", " ")
        ctx_dim = 512
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        self.register_buffer("token_prefix", embedding[:, : n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx :, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label=None):
        if label is None:
            prefix = self.token_prefix[:, :2, :]
            suffix = self.token_suffix
            stuff = self.token_suffix[:, -1, :].expand(7, -1).unsqueeze(0)
            return torch.cat([prefix, suffix, stuff], dim=1)

        cls_ctx = self.cls_ctx[label]
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)
        return torch.cat([prefix, cls_ctx, suffix], dim=1)


class Agg_PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        ctx_init = "A photo of a vehicle." if dataset_name in ("VehicleID", "veri") else "A photo of a person."
        ctx_init = ctx_init.replace("_", " ")
        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts
        self.embedding = embedding

    def forward(self):
        return self.embedding


class ConditionalPromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        ctx_init = (
            "A photo of a X X X X vehicle."
            if dataset_name in ("VehicleID", "veri")
            else "A photo of a X X X X person."
        ).replace("_", " ")

        ctx_dim = 512
        n_ctx = 4
        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts

        n_cls_ctx = 4
        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(768, 768 // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(768 // 16, ctx_dim * n_cls_ctx)),
        ]))
        self.register_buffer("token_prefix", embedding[:, : n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx :, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, img):
        cls_ctx = self.meta_net[img].reshape(img.shape[0], -1, 512)
        b = img.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)
        return torch.cat([prefix, cls_ctx, suffix], dim=1)


class PromptLearnerPose(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        if cfg.model.bpbreid.masks.preprocess == 'eight':
            posenames = [
                'background', 'head', 'left_arm', 'right_arm',
                'torso', 'left_leg', 'right_leg', 'left_feet', 'right_feet',
            ]
        elif cfg.model.bpbreid.masks.preprocess == 'five_v':
            posenames = ['background', 'head', 'upper_arms_torso', 'lower_arms_torso', 'legs', 'feet']

        n_cls = len(posenames)
        n_ctx = cfg.TRAINER.COOP.N_CTX
        ctx_init = cfg.TRAINER.COOP.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            if cfg.TRAINER.COOP.CSC:
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)

        posenames = [name.replace("_", " ") for name in posenames]
        name_lens = [len(_tokenizer.encode(name)) for name in posenames]
        prompts = [prompt_prefix + " " + name + "." for name in posenames]

        tokenized_prompts = torch.cat([clip.tokenize(p).cuda() for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

        # Lightweight Meta-Net for dynamic DiT-conditioned prompt shifts (zero-initialized)
        self.meta_net = nn.Sequential(
            nn.Linear(512, 512 // 16),
            nn.ReLU(inplace=True),
            nn.Linear(512 // 16, self.n_ctx * ctx_dim),
        )
        nn.init.constant_(self.meta_net[-1].weight, 0)
        nn.init.constant_(self.meta_net[-1].bias, 0)

    def forward(self, dit_global_feat=None):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        if dit_global_feat is not None:
            B = dit_global_feat.shape[0]
            shift = self.meta_net(dit_global_feat).view(B, self.n_ctx, 512)
            ctx = ctx.unsqueeze(0) + shift.unsqueeze(1)
        else:
            ctx = ctx.unsqueeze(0)

        prefix = self.token_prefix.unsqueeze(0).expand(ctx.shape[0], -1, -1, -1)
        suffix = self.token_suffix.unsqueeze(0).expand(ctx.shape[0], -1, -1, -1)
        return torch.cat([prefix, ctx, suffix], dim=2)


class AfterPoolingDimReduceLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_p=None):
        super(AfterPoolingDimReduceLayer, self).__init__()
        layers = [
            nn.Linear(input_dim, output_dim, bias=True),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        ]
        if dropout_p is not None:
            layers.append(nn.Dropout(p=dropout_p))

        self.layers = nn.Sequential(*layers)
        self._init_params()

    def forward(self, x):
        if x.dim() == 3:
            N, K, _ = x.size()
            x = self.layers(x.flatten(0, 1))
            return x.view(N, K, -1)
        return self.layers(x)

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


def create_checkpoint_fn(block_instance, h_val, w_val, skip_val):
    """Factory function to bind loop variables safely for gradient checkpointing."""
    def custom_forward(v, d):
        return block_instance(v, d, H=h_val, W=w_val, skip_comm=skip_val)
    return custom_forward


class InvertedModalityShuffleBlock(nn.Module):
    """Inverted bottleneck block with cross-modal channel shuffle and 2D depthwise conv."""

    def __init__(self, embed_dim=512, expand_ratio=2, drop_path=0.0):
        super().__init__()
        hidden_dim = int(embed_dim * expand_ratio)

        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_d = nn.LayerNorm(embed_dim)
        self.expand_v = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.expand_d = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.act_expand = nn.GELU()

        self.dwconv_v = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)
        self.dwconv_d = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)

        self.norm_dw_v = nn.LayerNorm(hidden_dim)
        self.norm_dw_d = nn.LayerNorm(hidden_dim)
        self.act_dw = nn.GELU()

        self.project_v = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.project_d = nn.Linear(hidden_dim, embed_dim, bias=False)

        self.se_v = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid(),
        )
        self.se_d = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid(),
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, vit_feat, dit_feat, H, W, skip_comm=False):
        B, L, _ = vit_feat.shape
        assert L == H * W, f"Sequence length {L} does not match H({H}) * W({W})"

        v_h = self.act_expand(self.expand_v(self.norm_v(vit_feat)))
        d_h = self.act_expand(self.expand_d(self.norm_d(dit_feat)))

        if not skip_comm:
            v_h1, v_h2 = v_h.chunk(2, dim=-1)
            d_h1, d_h2 = d_h.chunk(2, dim=-1)
            v_mixed = torch.cat([v_h1, d_h2], dim=-1)
            d_mixed = torch.cat([d_h1, v_h2], dim=-1)
        else:
            v_mixed, d_mixed = v_h, d_h

        v_mixed_2d = self.dwconv_v(v_mixed.permute(0, 2, 1).reshape(B, -1, H, W))
        v_mixed = self.act_dw(self.norm_dw_v(v_mixed_2d.flatten(2).permute(0, 2, 1)))

        d_mixed_2d = self.dwconv_d(d_mixed.permute(0, 2, 1).reshape(B, -1, H, W))
        d_mixed = self.act_dw(self.norm_dw_d(d_mixed_2d.flatten(2).permute(0, 2, 1)))

        v_out = self.project_v(v_mixed)
        d_out = self.project_d(d_mixed)

        v_out = v_out * self.se_v(v_out.mean(dim=1, keepdim=True))
        d_out = d_out * self.se_d(d_out.mean(dim=1, keepdim=True))

        return vit_feat + self.drop_path(v_out), dit_feat + self.drop_path(d_out)


class CascadedBiFusionNetwork(nn.Module):
    """Cascaded bidirectional fusion network with gradient checkpointing."""

    def __init__(
        self,
        num_layers=3,
        embed_dim=512,
        strategy_a_alt=False,
        strategy_b_drop=0.1,
        strategy_c_late=0,
        expand_ratio=2,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.strategy_a_alt = strategy_a_alt
        self.strategy_c_late = strategy_c_late

        dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]
        self.blocks = nn.ModuleList([
            InvertedModalityShuffleBlock(embed_dim=embed_dim, expand_ratio=expand_ratio, drop_path=dpr[i])
            for i in range(num_layers)
        ])

    def forward(self, vit_feat, dit_feat, H, W):
        curr_vit, curr_dit = vit_feat, dit_feat
        for i, block in enumerate(self.blocks):
            skip_comm = (i < self.strategy_c_late) or (self.strategy_a_alt and (i % 2 != 0))
            if self.training and curr_vit.requires_grad:
                ckpt_fn = create_checkpoint_fn(block, H, W, skip_comm)
                curr_vit, curr_dit = checkpoint.checkpoint(ckpt_fn, curr_vit, curr_dit)
            else:
                curr_vit, curr_dit = block(curr_vit, curr_dit, H=H, W=W, skip_comm=skip_comm)
        return curr_vit


class MaskedFeatureCompensator(nn.Module):
    """Semantic-Conditioned Variational Feature Compensator (SC-VFC).

    Models part-level feature distributions with a semantic conditional prior p(z|T),
    posterior q(z|F,T), reconstruction loss, conditional KL, and SIA-SupCon loss.
    """

    def __init__(
        self,
        embed_dim=512,
        latent_dim=128,
        num_heads=8,
        num_layers=2,
        dropout=0.1,
        tau=0.07,
        free_bits=0.005,
        logvar_min=-6.0,
        logvar_max=2.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.tau = tau
        self.free_bits = free_bits
        self.logvar_min = logvar_min
        self.logvar_max = logvar_max

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Posterior q(z | F, T)
        self.posterior_mu = nn.Linear(embed_dim, latent_dim)
        self.posterior_logvar = nn.Linear(embed_dim, latent_dim)

        # Semantic conditional prior p(z | T)
        prior_hidden = max(latent_dim, embed_dim // 4)
        self.prior_encoder = nn.Sequential(
            nn.Linear(embed_dim, prior_hidden),
            nn.GELU(),
            nn.Linear(prior_hidden, latent_dim * 2),
        )

        # Lightweight residual decoder
        self.latent_to_feature = nn.Linear(latent_dim, embed_dim)
        self.refine = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        # Training control states
        self.main_grad_scale = 0.0
        self.kl_beta = 0.0
        self.enable_kl_fix = os.environ.get("PMFC_KL_FIX", "1").strip().lower() in {"1", "true", "yes", "on"}
        if self.enable_kl_fix:
            self.register_buffer('step_counter', torch.tensor(0))
            self.anneal_steps = 5000.0
            self.beta_max = 1.0

        # Text-to-vision alignment adapter
        self.text_align = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.text_align_scale = nn.Parameter(torch.tensor(0.1))
        self.prompt_delta = nn.Parameter(torch.zeros(1, 8, embed_dim))

        self._init_layers()

    def _init_layers(self):
        nn.init.xavier_uniform_(self.posterior_mu.weight)
        nn.init.zeros_(self.posterior_mu.bias)

        nn.init.zeros_(self.posterior_logvar.weight)
        nn.init.constant_(self.posterior_logvar.bias, -2.0)

        for m in self.prior_encoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.latent_to_feature.weight)
        nn.init.zeros_(self.latent_to_feature.bias)

        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    @staticmethod
    def resolve_vae_pretrain_path(explicit_path: str = "", search_root: str = "") -> str:
        """Resolve pretrained VAE checkpoint path ('off'/'none' disables loading, 'auto' scans logs)."""
        env_val = os.environ.get("PMFC_VAE_PRETRAIN_CKPT", None)
        raw_val = (env_val if env_val is not None else explicit_path).strip()

        if raw_val.lower() in {"", "none", "off", "false", "0"}:
            return ""

        if raw_val.lower() != "auto":
            return raw_val if os.path.exists(raw_val) else ""

        if not search_root:
            this_dir = os.path.dirname(os.path.abspath(__file__))
            search_root = os.path.join(os.path.dirname(this_dir), "logs")

        if not os.path.isdir(search_root):
            return ""

        candidates = []
        for root, _, files in os.walk(search_root):
            for fname in files:
                if "best" in fname and (fname.endswith(".pth.tar") or fname.endswith(".pth")):
                    full_p = os.path.join(root, fname)
                    candidates.append((os.path.getmtime(full_p), full_p))

        if not candidates:
            return ""

        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    def load_pretrained(self, explicit_path: str = "", search_root: str = "", strict: bool = False):
        ckpt_path = self.resolve_vae_pretrain_path(explicit_path=explicit_path, search_root=search_root)
        if not ckpt_path:
            print("[SC-VFC] Pretrain loading skipped (random initialization active).")
            return

        raw = torch.load(ckpt_path, map_location="cpu")
        state = raw.get("state_dict", raw.get("model", raw)) if isinstance(raw, dict) else raw

        sub_state = {}
        for k, v in state.items():
            clean_k = k.replace("module.", "")
            if "vae_compensator." in clean_k:
                sub_state[clean_k.split("vae_compensator.", 1)[1]] = v

        model_state = self.state_dict()
        valid_state = {
            k: v.to(dtype=model_state[k].dtype, device=model_state[k].device)
            for k, v in sub_state.items()
            if k in model_state and model_state[k].shape == v.shape
        }

        if not valid_state:
            print(f"[SC-VFC] Warning: no matching vae_compensator keys in {ckpt_path}; keeping random init.")
            return

        missing, unexpected = self.load_state_dict(valid_state, strict=strict)
        print(
            f"[SC-VFC] Loaded {len(valid_state)}/{len(model_state)} tensors from {ckpt_path} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    def _guided_feature(self, x):
        """Scale backward gradient to the main backbone by main_grad_scale without altering forward values."""
        alpha = float(self.main_grad_scale)
        x_detach = x.detach()
        return x_detach + alpha * (x - x_detach)

    def _reparameterize(self, mu, logvar):
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def _conditional_kl(self, mu_q, logvar_q, mu_p, logvar_p, soft_vis):
        with torch.cuda.amp.autocast(enabled=False):
            mu_q, logvar_q = mu_q.float(), logvar_q.float()
            mu_p, logvar_p = mu_p.float(), logvar_p.float()

            var_q = torch.exp(logvar_q)
            var_p = torch.exp(logvar_p)

            kl_dim = 0.5 * (
                logvar_p - logvar_q + (var_q + (mu_q - mu_p).pow(2)) / (var_p + 1e-8) - 1.0
            )
            if self.free_bits > 0:
                kl_dim = torch.clamp(kl_dim, min=self.free_bits)

            kl_part = kl_dim.mean(dim=-1)
            vis = soft_vis.float()
            kl_weight = 0.25 * vis + 1.0 * (1.0 - vis)
            return (kl_part * kl_weight).sum() / (kl_weight.sum() + 1e-6)

    def _reconstruction_loss(self, compensated_features, target_features, soft_vis):
        visible = soft_vis > 0.2
        if not visible.any():
            return compensated_features.sum() * 0.0

        pred = compensated_features[visible].float()
        target = target_features.detach()[visible].float()
        weight = soft_vis[visible].detach().float()

        pred_norm = F.normalize(pred, dim=-1)
        target_norm = F.normalize(target, dim=-1)
        cosine_loss_per_part = 1.0 - (pred_norm * target_norm).sum(dim=-1)
        cosine_loss = (cosine_loss_per_part * weight).sum() / (weight.sum() + 1e-12)

        smooth_loss_per_part = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=-1)
        smooth_loss = (smooth_loss_per_part * weight).sum() / (weight.sum() + 1e-12)

        return (cosine_loss + 0.1 * smooth_loss).to(compensated_features.dtype)

    def _sia_supcon_loss(self, compensated_features, reference_features, soft_vis, pids, teacher_target=None):
        N, K, _ = compensated_features.shape
        device = compensated_features.device

        if teacher_target is not None:
            comp_feat = compensated_features.flatten(0, 1)
            real_feat = teacher_target.detach().flatten(0, 1)
            k_idx = torch.arange(K, device=device).unsqueeze(0).expand(N, K).flatten()
            pid_idx = (
                pids.unsqueeze(1).expand(N, K).flatten()
                if pids is not None
                else torch.arange(N, device=device).unsqueeze(1).expand(N, K).flatten()
            )
            sia_weight = None
        else:
            visible = soft_vis > 0.2
            if not visible.any():
                return compensated_features.sum() * 0.0

            comp_feat = compensated_features[visible]
            real_feat = reference_features.detach()[visible]
            k_idx = torch.arange(K, device=device).unsqueeze(0).expand(N, K)[visible]
            pid_idx = (
                pids.unsqueeze(1).expand(N, K)[visible]
                if pids is not None
                else torch.arange(N, device=device).unsqueeze(1).expand(N, K)[visible]
            )
            sia_weight = soft_vis[visible].detach().float()

        if comp_feat.numel() == 0:
            return compensated_features.sum() * 0.0

        comp_feat_norm = F.normalize(comp_feat.float(), p=2, dim=-1)
        real_feat_norm = F.normalize(real_feat.float(), p=2, dim=-1)

        with torch.cuda.amp.autocast(enabled=False):
            logits = (torch.matmul(comp_feat_norm, real_feat_norm.t()) / float(self.tau)).float()

        same_pid = pid_idx.unsqueeze(1) == pid_idx.unsqueeze(0)
        same_part = k_idx.unsqueeze(1) == k_idx.unsqueeze(0)

        # Symmetry-aware positive pairs for 8-part layout
        is_sym = torch.zeros_like(same_part, dtype=torch.bool)
        if K == 8:
            sym_pairs = [(1, 2), (4, 5), (6, 7)]
            row_part, col_part = k_idx.unsqueeze(1), k_idx.unsqueeze(0)
            for l, r in sym_pairs:
                is_sym = is_sym | ((row_part == l) & (col_part == r)) | ((row_part == r) & (col_part == l))

        pos_mask = same_pid & (same_part | is_sym)

        logits_max = logits.max(dim=1, keepdim=True).values
        logits_stable = logits - logits_max.detach()
        exp_logits = torch.exp(logits_stable)
        log_prob = logits_stable - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.float().sum(dim=1)
        valid_anchor = pos_count > 0
        if not valid_anchor.any():
            return compensated_features.sum() * 0.0

        mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1) / (pos_count + 1e-12)

        if sia_weight is not None:
            weight = sia_weight[valid_anchor]
            loss = ((-mean_log_prob_pos[valid_anchor]) * weight).sum() / (weight.sum() + 1e-12)
        else:
            loss = -mean_log_prob_pos[valid_anchor].mean()

        return loss.to(compensated_features.dtype)

    def forward(
        self,
        part_features,
        soft_vis,
        global_features_cond=None,
        memory_features_cond=None,
        teacher_target=None,
        text_prompts=None,
        pids=None,
    ):
        N, K, D = part_features.shape
        assert D == self.embed_dim

        original_dtype = part_features.dtype
        weight_dtype = next(self.transformer.parameters()).dtype

        guided_features = self._guided_feature(part_features).to(weight_dtype)
        reference_features = part_features.detach()
        vis_weight = soft_vis.unsqueeze(-1).to(weight_dtype)

        # Body-part semantic prior
        if text_prompts is not None:
            raw_text = text_prompts.detach().to(weight_dtype)
            aligned_text = raw_text + self.text_align_scale * self.text_align(raw_text)
            if raw_text.size(1) == self.prompt_delta.size(1):
                semantic_prior = aligned_text + self.prompt_delta.to(weight_dtype)
            else:
                semantic_prior = aligned_text
        else:
            semantic_prior = self.mask_token.to(weight_dtype).expand(N, K, D)

        part_tokens = guided_features * vis_weight + semantic_prior * (1.0 - vis_weight)

        prompt_list = []
        if memory_features_cond is not None:
            prompt_list.append(memory_features_cond.unsqueeze(1).detach().to(weight_dtype))
        if global_features_cond is not None:
            prompt_list.append(global_features_cond.unsqueeze(1).detach().to(weight_dtype))

        offset = len(prompt_list)
        input_tokens = torch.cat(prompt_list + [part_tokens], dim=1) if offset > 0 else part_tokens

        with torch.cuda.amp.autocast(enabled=False):
            hidden = self.transformer(input_tokens.float())
        part_hidden = hidden[:, offset:, :]

        # Posterior q(z|F,T) and semantic conditional prior p(z|T)
        mu_q = self.posterior_mu(part_hidden)
        logvar_q = self.posterior_logvar(part_hidden).clamp(self.logvar_min, self.logvar_max)

        prior_stats = self.prior_encoder(semantic_prior.float())
        mu_p, logvar_p = torch.chunk(prior_stats, chunks=2, dim=-1)
        logvar_p = logvar_p.clamp(self.logvar_min, self.logvar_max)

        # Variational sampling & residual decoding
        z = self._reparameterize(mu_q, logvar_q)
        base_feature = self.latent_to_feature(z)
        compensated_features = (base_feature + self.residual_scale * self.refine(base_feature)).to(original_dtype)

        # Conditional KL, reconstruction, and SIA-SupCon losses
        if self.training and getattr(self, "enable_kl_fix", False):
            current_step = float(self.step_counter.item())
            self.kl_beta = float(self.beta_max) * min(1.0, current_step / max(float(self.anneal_steps), 1.0))
            self.step_counter += 1

        raw_kl_loss = self._conditional_kl(mu_q, logvar_q, mu_p, logvar_p, soft_vis)
        kl_loss = (float(self.kl_beta) * raw_kl_loss).to(original_dtype)
        recon_loss = self._reconstruction_loss(compensated_features, reference_features, soft_vis)
        sia_loss = self._sia_supcon_loss(
            compensated_features, reference_features, soft_vis, pids, teacher_target=teacher_target
        )

        vis_mask = soft_vis.unsqueeze(-1).to(original_dtype)
        final_features = reference_features * vis_mask + compensated_features * (1.0 - vis_mask)

        # Min-Max normalized per-image uncertainty -> confidence in [0, 1]
        uncertainty = torch.exp(logvar_q).mean(dim=-1)
        u_min = uncertainty.min(dim=1, keepdim=True)[0]
        u_max = uncertainty.max(dim=1, keepdim=True)[0]
        uncertainty_norm = (uncertainty - u_min) / (u_max - u_min + 1e-6)
        vae_confidence = 1.0 - uncertainty_norm

        return final_features, kl_loss, recon_loss, sia_loss, vae_confidence


class CrossGraphMatchingCompensator(nn.Module):
    """Multi-layer topology-aware cross-graph matcher."""

    def __init__(self, embed_dim=512, num_heads=8, num_layers=2, parts_num=8):
        super().__init__()
        self.parts_num = parts_num
        self.num_layers = num_layers

        self.matchers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.topo_mask = nn.Parameter(torch.zeros(parts_num, parts_num))
        self._initialize_topology()

    def _initialize_topology(self):
        nn.init.constant_(self.topo_mask, float('-inf'))
        with torch.no_grad():
            for i in range(self.parts_num):
                self.topo_mask[i, i] = 0.0

            if self.parts_num == 8:
                for u, v in [(2, 3), (4, 5), (6, 7), (1, 2), (1, 3), (1, 4), (1, 5), (4, 6), (5, 7)]:
                    self._add_edge(u, v)
            elif self.parts_num == 5:
                for u, v in [(3, 4), (0, 1), (1, 2), (2, 3), (2, 4)]:
                    self._add_edge(u, v)
            else:
                for i in range(self.parts_num - 1):
                    self._add_edge(i, i + 1)

    def _add_edge(self, idx1, idx2):
        self.topo_mask[idx1, idx2] = 0.0
        self.topo_mask[idx2, idx1] = 0.0

    def forward(self, part_features, visibility, memory_part_features, text_features=None):
        N, K, D = part_features.size()
        weight_dtype = next(self.matchers[0].parameters()).dtype
        original_dtype = part_features.dtype

        vis_mask = visibility.unsqueeze(-1).to(weight_dtype)
        mask_tokens = self.mask_token.to(weight_dtype).expand(N, K, D)

        instance_nodes = part_features.detach().to(weight_dtype) * vis_mask + mask_tokens * (1 - vis_mask)
        memory_nodes = memory_part_features.detach().to(weight_dtype)

        if text_features is not None:
            instance_nodes = instance_nodes + text_features.to(weight_dtype)

        with torch.cuda.amp.autocast(enabled=False):
            curr_query = instance_nodes
            for i in range(self.num_layers):
                matched_out, _ = self.matchers[i](
                    query=curr_query, key=memory_nodes, value=memory_nodes, attn_mask=self.topo_mask
                )
                curr_query = self.norms[i](curr_query + matched_out)
            matched_features = curr_query

        matched_features = matched_features.to(original_dtype)
        vis_mask_orig = visibility.unsqueeze(-1).to(original_dtype)
        final_features = part_features.detach() * vis_mask_orig + matched_features * (1 - vis_mask_orig)
        return final_features, matched_features


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class ProxyTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=768, nhead=8, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, tgt, memory, query_pos=None):
        q = k = v = self.norm1(tgt)
        if query_pos is not None:
            q = q + query_pos
            k = k + query_pos
        tgt = tgt + self.dropout(self.self_attn(q, k, v)[0])

        tgt2 = self.norm2(tgt)
        if query_pos is not None:
            tgt2 = tgt2 + query_pos
        tgt3, attn_weights = self.multihead_attn(query=tgt2, key=memory, value=memory)
        tgt = tgt + self.dropout(tgt3)

        tgt = tgt + self.dropout(self.mlp(self.norm3(tgt)))
        return tgt, attn_weights


class ProxyTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)

    def forward(self, tgt, memory, query_pos=None):
        output = tgt
        last_attn = None
        for layer in self.layers:
            output, last_attn = layer(output, memory, query_pos=query_pos)
        return output, last_attn
