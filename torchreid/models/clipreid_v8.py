import torch
import torch.nn as nn
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from .clip.model import Transformer
_tokenizer = _Tokenizer()
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from collections import OrderedDict
import torch.nn.functional as F
# from visualizer import get_local
from torchreid.utils.constants import *
from diffusers import AutoencoderKL
# from DiT.models import DiT_XL_2 # 假设你将 DiT 代码放在此路径
# ==============================================================
# 终极暴力寻址：直接在 profd.py 内部强行将 ProFD_v2 根目录加入系统路径
# ==============================================================
import sys
import os
import torch.utils.checkpoint as checkpoint
import functools  # 🚀 必须在文件顶部或此处引入
# __file__ 是当前 profd.py 的路径 (.../ProFD_v2/torchreid/models/profd.py)
_current_dir = os.path.dirname(os.path.abspath(__file__))      # 退到 models/ 目录
_torchreid_dir = os.path.dirname(_current_dir)                 # 退到 torchreid/ 目录
_project_root = os.path.dirname(_torchreid_dir)                # 退到 ProFD_v2/ 根目录

if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# 寻址完毕，直接导入（哪怕在天涯海角也能找到）
from DiT.models import DiT_XL_2
# ==============================================================
from torchreid.models.clip.transformer import get_2d_sincos_pos_embed_rectangular
import copy
class BNClassifier(nn.Module):
    # Source: https://github.com/upgirlnana/Pytorch-Person-REID-Baseline-Bag-of-Tricks
    def __init__(self, in_dim, class_num):
        super(BNClassifier, self).__init__()

        self.in_dim = in_dim
        self.class_num = class_num

        self.bn = nn.BatchNorm1d(self.in_dim)
        self.bn.bias.requires_grad_(False)  # BoF: this doesn't have a big impact on perf according to author on github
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
                nn.init.normal_(m.weight, 0, 0.001)  # ResNet = 0.01, Bof and ISP-reid = 0.001
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


########################################
#            Pooling heads             #
########################################

def init_part_attention_pooling_head(normalization, pooling, dim_reduce_output):
    if pooling == 'gap':
        parts_attention_pooling_head = GlobalAveragePoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gmp':
        parts_attention_pooling_head = GlobalMaxPoolingHead(dim_reduce_output, normalization)
    elif pooling == 'gwap':
        parts_attention_pooling_head = GlobalWeightedAveragePoolingHead(dim_reduce_output, normalization)
    else:
        raise ValueError('pooling type {} not supported'.format(pooling))
    return parts_attention_pooling_head


class GlobalMaskWeightedPoolingHead(nn.Module):
    def __init__(self, depth, normalization='identity'):
        super().__init__()
        if normalization == 'identity':
            self.normalization = nn.Identity()
        elif normalization == 'batch_norm_3d':
            self.normalization = torch.nn.BatchNorm3d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_2d':
            self.normalization = torch.nn.BatchNorm2d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        elif normalization == 'batch_norm_1d':
            self.normalization = torch.nn.BatchNorm1d(depth, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        else:
            raise ValueError('normalization type {} not supported'.format(normalization))

    def forward(self, features, part_masks):
        part_masks = torch.unsqueeze(part_masks, 2)
        features = torch.unsqueeze(features, 1)
        parts_features = torch.mul(part_masks, features)

        N, M, _, _, _ = parts_features.size()
        parts_features = parts_features.flatten(0, 1)
        parts_features = self.normalization(parts_features)
        parts_features = self.global_pooling(parts_features)
        parts_features = parts_features.view(N, M, -1)
        return parts_features

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.001)  # ResNet = 0.01, Bof and ISP-reid = 0.001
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
        part_masks_sum = torch.sum(part_masks.flatten(0, 1), dim=(-2, -1))
        part_masks_sum = torch.clamp(part_masks_sum, min=1e-6)
        parts_features_avg = torch.div(parts_features, part_masks_sum)
        parts_features = parts_features_avg.view(N, M, -1)
        return parts_features

class PromptEncoderWithoutPositionemb(nn.Module):
    def __init__(self, prompt_num=17,
                 transformer_width=512,
                 transformer_heads=8,
                 transformer_layers=1,
                 embed_dim=1024,
                 pretrained=None, **kwargs):
        super().__init__()

        self.pretrained = pretrained

        self.prompt_num = prompt_num

        self.transformer = Transformer(
            width=transformer_width,
            layers=transformer_layers,
            heads=transformer_heads,
            attn_mask=None
        )

        self.embed_dim = embed_dim

        # self.positional_embedding = nn.Parameter(torch.empty(self.prompt_num, transformer_width))
        self.ln_final = nn.LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))

    def init_weights(self, pretrained=None):
        return None

    def forward(self, prompt_emb):
        B, K, C = prompt_emb.shape

        x = prompt_emb
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)
        x = x.reshape(B, K, self.embed_dim)
        return x

class TransformerDecoderLayer(nn.Module):
    def __init__(
            self,
            d_model,
            nhead,
            dropout=0.1,
    ):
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
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x, mem):
        q = k = v = self.norm1(x)
        x = x + self.self_attn(q, k, v)[0]
        q = self.norm2(x)
        x = x + self.cross_attn(q, mem, mem)[0]
        x = x + self.dropout(self.mlp(self.norm3(x)))
        return x


class ContextDecoder(nn.Module):
    def __init__(self,
                 transformer_width=256,
                 transformer_heads=4,
                 transformer_layers=6,
                 visual_dim=1024,
                 dropout=0.1,
                 **kwargs):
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
            TransformerDecoderLayer(transformer_width, transformer_heads, dropout) for _ in range(transformer_layers)
        ])

        self.out_proj = nn.Sequential(
            nn.LayerNorm(transformer_width),
            nn.Linear(transformer_width, visual_dim)
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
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

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0], device=x.device), tokenized_prompts.argmax(dim=-1).to(x.device)] @ self.text_projection
        return x



class build_transformer(nn.Module):
    def __init__(self, num_classes,camera_num=0,view_num=0, cfg= None):
        super(build_transformer, self).__init__()
        self.model_cfg = cfg.model.bpbreid
        self.model_name = cfg.model.bpbreid.backbone
        self.parts_num = self.model_cfg.masks.parts_num
        self.num_classes = num_classes
        self.upsample = self.model_cfg.upsample
        # use shared weights/parameters between each part branch for the identity classifier
        self.shared_parts_id_classifier = self.model_cfg.shared_parts_id_classifier
        # use continuous or binary visibility scores at train time:
        self.training_binary_visibility_score = self.model_cfg.training_binary_visibility_score
        # use continuous or binary visibility scores at test time:
        self.testing_binary_visibility_score = self.model_cfg.testing_binary_visibility_score

        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.sie_coe = cfg.model.bpbreid.SIE_COE

        if self.model_name == 'ViT-B-16' and cfg.model.bpbreid.SIE_CAMERA:
            self.cam_num = camera_num
            self.view_num = view_num
            if camera_num>0 or view_num>0:
                print('camera_num: {}, view_num: {}'.format(camera_num, view_num))
            if camera_num > 1 and view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num * view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=.02)
                print('camera number is : {} and viewpoint number is : {}'.format(camera_num, view_num))
                print('using SIE_Lambda is : {}'.format(self.sie_coe))
            elif camera_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(camera_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=.02)
                print('camera number is : {}'.format(camera_num))
                print('using SIE_Lambda is : {}'.format(self.sie_coe))
            elif view_num > 1:
                self.sie_embed = nn.Parameter(torch.zeros(view_num, 1, self.in_planes))
                trunc_normal_(self.sie_embed, std=.02)
                print('viewpoint number is : {}'.format(view_num))
                print('using SIE_Lambda is : {}'.format(self.sie_coe))


        self.prompt_encoder = PromptEncoderWithoutPositionemb(prompt_num=self.parts_num + 1, transformer_width=512,
                                                              transformer_heads=8, transformer_layers=1, embed_dim=512)
        self.context_decoder = ContextDecoder(transformer_width=256, transformer_heads=4, transformer_layers=3,
                                              visual_dim=512, dropout=0.1)

        # Init pooling layers
        self.dim_reduce_output=512
        self.global_pooling_head = nn.AdaptiveAvgPool2d(1)
        self.foreground_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.background_attention_pooling_head = GlobalAveragePoolingHead(self.dim_reduce_output)
        self.parts_attention_pooling_head = init_part_attention_pooling_head(self.model_cfg.normalization,
                                                                             self.model_cfg.pooling,
                                                                             self.dim_reduce_output)
        # Init id classifier
        self.global_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.background_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.foreground_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        self.concat_parts_identity_classifier = BNClassifier(self.parts_num * self.dim_reduce_output, self.num_classes)
        if self.shared_parts_id_classifier:
            # the same identity classifier weights are used for each part branch
            self.parts_identity_classifier = BNClassifier(self.dim_reduce_output, self.num_classes)
        else:
            # each part branch has its own identity classifier
            self.parts_identity_classifier = nn.ModuleList(
                [
                    BNClassifier(self.dim_reduce_output, self.num_classes)
                    for _ in range(self.parts_num)
                ]
            )
        #after pooling dim reduce layer
        spatial_feature_size = 768
        self.global_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.foreground_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.background_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)
        self.parts_after_pooling_dim_reduce = AfterPoolingDimReduceLayer(spatial_feature_size, self.dim_reduce_output)

        self.h_resolution = int((cfg.data.height - 16) // cfg.model.bpbreid.stride_size[0] + 1)
        self.w_resolution = int((cfg.data.width - 16) // cfg.model.bpbreid.stride_size[1] + 1)
        self.vision_stride_size = cfg.model.bpbreid.stride_size
        clip_model = load_clip_to_cpu(cfg, self.model_name, self.h_resolution, self.w_resolution,
                                      self.vision_stride_size, self.num_classes)
        clip_model.to("cuda")

        self.image_encoder = clip_model.visual

        self.pose_prompt_learner = PromptLearnerPose(cfg, clip_model)
        self.text_encoder = TextEncoder(clip_model)
        scale = 768 ** -0.5
        self.visual_projector = nn.Parameter(scale * torch.randn(768, 768))

        # ==========================================
        # Diff-Feat 模块初始化 (端到端双模型联合特征器)
        # ==========================================
        # 1. 读取总开关 (兼容未配置该参数的情况)
        self.enable_diff_feat = getattr(cfg.model.bpbreid.diff_feat, 'enable', False)
        self.use_shortcut_fused=getattr(cfg.model.bpbreid.diff_feat, 'use_shortcut_fused', False)
        self.use_dynamic_prompt=getattr(cfg.model.bpbreid.diff_feat, 'use_dynamic_prompt', False)
        self._pure_dit_parts = getattr(cfg.model.bpbreid.diff_feat, 'pure_dit_parts', False)
        # 👇 [就是缺了这一行！请务必补上！] 2. 读取独立分类器开关
        self.use_separate_classifier = getattr(cfg.model.bpbreid.diff_feat, 'use_separate_classifier', False)
        print(f"🌟 [Diff-Feat] 增强模块全局状态: {'🟢 ON' if self.enable_diff_feat else '🔴 OFF'}")

        if self.enable_diff_feat:
            # 1. 挂载稳定性极佳的 SOTA VAE 并彻底冻结
            # 可能的路径列表（按优先级）
            possible_paths = [
                "/home/Xiexiaohao/Py_Project/sd-vae-ft-mse",
                "/home/xxh/Py_Project/sd-vae-ft-mse",
                "sd-vae-ft-mse",  # 当前工作目录
            ]

            sd_vae_ckpt_path = ''
            for path in possible_paths:
                if os.path.exists(path):
                    sd_vae_ckpt_path = path
                    print(f"✅ 找到 sd_vae 权重，正在加载 {sd_vae_ckpt_path} ...")
                    break
            self.vae = AutoencoderKL.from_pretrained(sd_vae_ckpt_path)

            self.vae.eval()
            self.vae.to(torch.float16)  # 👈 加上这行，直接把 VAE 显存砍半！
            for param in self.vae.parameters():
                param.requires_grad = False
            # 🚀 救命修复 2：开启 VAE 切片机制，显存峰值直线下降，性能 0 损失！
            self.vae.enable_slicing()
            # # 2. 挂载 DiT-XL/2 (后续可开放 Layer 11/12 参数进行联合微调)
            # self.dit_encoder = DiT_XL_2(pretrained=True)
            # # 3. 计算矩形分辨率下的 Patch 维度并重置 DiT 位置编码
            # # 假设原始图像为 256x128
            # # VAE 下采样倍率为 8 -> Latent 为 32x16
            # # DiT Patch size 为 2 -> Token 序列维度为 16x8 (即 grid_h=16, grid_w=8)
            # self.grid_h = cfg.data.height // 16
            # self.grid_w = cfg.data.width // 16
            # num_patches = self.grid_h * self.grid_w
            # # 覆盖原有的正方形 pos_embed
            # self.dit_encoder.pos_embed = nn.Parameter(
            #     torch.zeros(1, num_patches, 1152), requires_grad=False
            # )
            # pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            # self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))

            # # ==========================================
            # # 1. 实例化 DiT (去掉导致报错的 pretrained 参数)
            # # ==========================================
            # self.dit_encoder = DiT_XL_2()
            #
            # # ==========================================
            # # 2. 宽容加载官方权重 (解决随机初始化问题)
            # # ==========================================
            # ckpt_path = "/home/Xiexiaohao/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt"
            # if os.path.exists(ckpt_path):
            #     print(f"✅ 找到 DiT 权重，正在加载 {ckpt_path} ...")
            #     # 官方权重带有 ema，我们使用 ema 权重
            #     state_dict = torch.load(ckpt_path, map_location="cpu")
            #     if "ema" in state_dict:
            #         state_dict = state_dict["ema"]
            #     elif "model" in state_dict:
            #         state_dict = state_dict["model"]
            #
            #     # ⚠️ 极其重要：strict=False！
            #     # 因为我们的类别数不同，且马上要魔改 pos_embed 形状，必须允许不匹配！
            #     self.dit_encoder.load_state_dict(state_dict, strict=False)
            #     print("✅ DiT 官方预训练权重加载完毕！")
            # else:
            #     print(f"🚨 警告: 找不到 {ckpt_path}！DiT 将随机初始化，特征提取将失效！")
            #
            # # ==========================================
            # # 3. 覆盖二维矩形位置编码 (必须在加载权重【之后】进行)
            # # ==========================================
            # # 计算当前矩形分辨率下的 Patch 维度 (原始图像 / 16)
            # self.grid_h = cfg.data.height // 16
            # self.grid_w = cfg.data.width // 16
            # num_patches = self.grid_h * self.grid_w
            #
            # # 强制替换为适合当前分辨率的矩形位置编码
            # self.dit_encoder.pos_embed = nn.Parameter(
            #     torch.zeros(1, num_patches, 1152), requires_grad=False
            # )
            # pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            # self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))
            # ==========================================
            # 1. 实例化 DiT (先用默认的方形尺寸骗过它的初始化检查)
            # ==========================================
            latent_h = cfg.data.height // 8  # 256 // 8 = 32
            latent_w = cfg.data.width // 8  # 128 // 8 = 16

            # ⚠️ 极其关键：传 32 (正方形) 让它安稳度过带有硬编码开方的初始化！
            self.dit_encoder = DiT_XL_2(input_size=32)

            # # ==========================================
            # # 2. 宽容加载官方权重
            # # ==========================================
            # # ckpt_path = "DiT-XL-2-256x256.pt"
            # ckpt_path = "/home/Xiexiaohao/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt"
            # 可能的路径列表（按优先级）
            possible_paths = [
                "/home/xxh/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt",
                "/home/Xiexiaohao/Py_Project/ProFD_v2/DiT/pre_train/DiT-XL-2-256x256.pt",
                "DiT-XL-2-256x256.pt",  # 当前工作目录
            ]
            ckpt_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    ckpt_path = path
                    break
            if ckpt_path is not None:
                print(f"✅ 找到 DiT 权重，正在加载 {ckpt_path} ...")
                state_dict = torch.load(ckpt_path, map_location="cpu")
                if "ema" in state_dict:
                    state_dict = state_dict["ema"]
                elif "model" in state_dict:
                    state_dict = state_dict["model"]

                # strict=False 完美加载所有卷积和Transformer权重，静默跳过稍后要覆盖的部分
                self.dit_encoder.load_state_dict(state_dict, strict=False)
                print("✅ DiT 官方预训练权重加载完毕！")
            else:
                print(f"🚨 警告: 找不到 {ckpt_path}！DiT 将随机初始化！")

            # ==========================================
            # 3. ⭐️ 核心破解：动态劫持并篡改底层 PatchEmbed 的认知 ⭐️
            # ==========================================
            self.grid_h = latent_h // 2
            self.grid_w = latent_w // 2
            num_patches = self.grid_h * self.grid_w

            self.dit_encoder.x_embedder.img_size = (latent_h, latent_w)
            self.dit_encoder.x_embedder.grid_size = (self.grid_h, self.grid_w)
            self.dit_encoder.x_embedder.num_patches = num_patches
            self.dit_encoder.unpatchify = lambda x: x

            # =========================================================
            # 👇 [黄金优化 - 动态升级版] 物理截断：切掉不需要的后续网络！
            # =========================================================
            # 读取你想提取的层数索引 (比如 11)
            self.layer_index = cfg.model.bpbreid.diff_feat.layer_index

            # 自动截断：如果索引用 11，我们就保留前 12 个 Block (0 到 11)
            # 这样你在调参时，显存消耗会自动跟着你的层数动态变化，绝不多浪费一丝显存！
            self.dit_encoder.blocks = self.dit_encoder.blocks[:self.layer_index + 1]



            # 1. 总体设为 eval 并冻结所有参数 (打底)
            self.dit_encoder.eval()
            self.unfreeze_last_Nlayer = getattr(cfg.model.bpbreid.diff_feat, 'unfreeze_last_Nlayer', 0)
            # ==========================================
            # 🌟 修复 1：安全边界 (layer_index 是 0 基底，总层数要 + 1)
            # ==========================================
            self.unfreeze_last_Nlayer = min(self.unfreeze_last_Nlayer, self.layer_index + 1)
            # 计算出：究竟从第几个 Block 开始全解冻？
            unfreeze_start_idx = (self.layer_index + 1) - self.unfreeze_last_Nlayer
            # 2. 精准的按名解冻遍历
            for name, param in self.dit_encoder.named_parameters():
                is_trainable = False  # 默认全部冻结
                # ------------------------------------------------
                # 策略 A：解冻最后的 N 层 (动态解析层数)
                # ------------------------------------------------
                if "blocks." in name:
                    # 巧妙提取出当前层数数字，比如 "blocks.10.attn..." 提取出 10
                    block_idx = int(name.split("blocks.")[1].split(".")[0])
                    # 如果当前层数大于等于起始层，则全解冻！
                    if block_idx >= unfreeze_start_idx:
                        is_trainable = True
                # ------------------------------------------------
                # 策略 B：DiT 原生 Adapter (adaLN 调制层) 解冻
                # ------------------------------------------------
                elif "adaLN_modulation" in name or "norm" in name:
                    is_trainable = True
                # ------------------------------------------------
                # 策略 C：隐式 Adapter (投影层) 解冻
                # ------------------------------------------------
                elif "proj" in name:
                    is_trainable = True
                # ------------------------------------------------
                # 策略 D：位置与图像块嵌入层解冻
                # ------------------------------------------------
                elif "pos_embed" in name or "x_embedder" in name:
                    is_trainable = True
                # 实施状态
                param.requires_grad = is_trainable
                # ==========================================
                # 🚀 第二斧：只把不需要更新的死权重转为 FP16！
                # autocast 会完美兼容它们的混合精度运算，数学上 100% 等价
                # ==========================================
                if not is_trainable:
                    param.data = param.data.half()
            # ==========================================
            # 🌟 修复 3：防止 [-0:] 造成的全员开启 Bug
            # 只有真正需要解冻层数大于 0 时，才去拨动 train() 模式
            # ==========================================
            if self.unfreeze_last_Nlayer > 0:
                self.dit_encoder.blocks[-self.unfreeze_last_Nlayer:].train()

            # # ==========================================
            # # 🚀 [暴力美学] DiT 截断后全量微调 (Full Fine-Tuning)
            # # ==========================================
            # # 直接把截断后保留下来的所有 DiT 结构设为训练模式，并全量解冻梯度
            # self.dit_encoder.train()
            # for param in self.dit_encoder.parameters():
            #     param.requires_grad = True




            # ==========================================
            # 4. 覆盖二维矩形位置编码
            # ==========================================
            # 强行覆盖掉它刚才错误生成的正方形位置编码
            self.dit_encoder.pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, 1152), requires_grad=False
            )
            pos_embed_rect = get_2d_sincos_pos_embed_rectangular(1152, self.grid_h, self.grid_w)
            self.dit_encoder.pos_embed.data.copy_(torch.from_numpy(pos_embed_rect).float().unsqueeze(0))
            # 3. 🎯 精准解冻：解冻 DiT 的位置编码 (可选，让它适应 ReID 的分辨率)
            if hasattr(self.dit_encoder, 'pos_embed') and self.dit_encoder.pos_embed is not None:
                self.dit_encoder.pos_embed.requires_grad = True

            # 4. 投影层 (对应 Diff-Feat 的 Linear Addition，将两路模型映射到 512 维)
            # self.dit_proj = nn.Sequential(
            #     nn.LayerNorm(1152),
            #     nn.Linear(1152, 512, bias=False)
            # )
            # # 👇 [加入这行救命代码] 零初始化投影层最后一步
            # # 确保在 Epoch 0 时，proj_dit 输出全为 0，fused = clip_feat + 0
            # # 这样网络会平滑地从纯 CLIP 基线开始，慢慢学习融合 DiT 特征
            # nn.init.constant_(self.dit_proj[1].weight, 0)
            # 为“直接相加”准备对应的双投影层
            self.dit_proj_768 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 768, bias=False))
            self.dit_proj_512 = nn.Sequential(nn.LayerNorm(1152), nn.Linear(1152, 512, bias=False))
            # nn.init.constant_(self.dit_proj_768[1].weight, 0)
            # nn.init.constant_(self.dit_proj_512[1].weight, 0)
            # 🚨 修复 1：绝对不能用 0 初始化！改用微小的标准差初始化，保证特征有方向
            trunc_normal_(self.dit_proj_768[1].weight, std=0.02)
            trunc_normal_(self.dit_proj_512[1].weight, std=0.02)


            # 🚨 [删除] 彻底删掉下面这块 self.clip_proj 的代码！self.clip_proj 是一个随机初始化的线性层！你把完美对齐的 CLIP 视觉特征通过一个随机矩阵乘法，强行扭曲到了一个未知的空间，然后拿这个扭曲的特征去和原生的文本特征算点积！
            # self.clip_proj = nn.Sequential(
            #     nn.LayerNorm(self.in_planes_proj),  # ViT-B 是 512
            #     nn.Linear(self.in_planes_proj, 512, bias=False)
            # )

            # # 预先计算加噪用的 alpha_t 和 sigma_t (以 t=30 为例)
            # # 实际代码中可用 diffusion scheduler 提取，这里使用简化常数加速推理
            # self.t_diff = 30
            # self.alpha_t = 0.985  # 根据 Linear Scheduler 换算出的标量 (示例值)
            # self.sigma_t = 0.172  # 根据 Linear Scheduler 换算出的标量 (示例值)
            # =========================================================
            # 动态读取 Timestep，并严格按照 DiT 的 Linear Schedule 自动推导加噪系数
            # =========================================================
            self.t_diff = cfg.model.bpbreid.diff_feat.timestep

            # 1. 完美复刻 DiT 的 Linear Beta Schedule (1000步, 0.0001 -> 0.02)
            betas = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float64)

            # 2. 计算累积乘积 alphas_cumprod
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)

            # 3. 精准提取当前 timestep 的 alpha_t 和 sigma_t (还原为 float32 加速计算)
            # 注意：timestep 索引从 0 开始，所以 t=30 对应的索引就是 30
            self.alpha_t = torch.sqrt(alphas_cumprod[self.t_diff]).float().item()
            self.sigma_t = torch.sqrt(1.0 - alphas_cumprod[self.t_diff]).float().item()
            # 可选项：独立分类器
            if self.use_separate_classifier:
                self.dit_global_classifier = BNClassifier(512, self.num_classes)
                self.dit_background_classifier = BNClassifier(512, self.num_classes)
                self.dit_foreground_classifier = BNClassifier(512, self.num_classes)
                self.dit_concat_parts_classifier = BNClassifier(self.parts_num * 512, self.num_classes)
                if self.shared_parts_id_classifier:
                    self.dit_parts_classifier = BNClassifier(512, self.num_classes)
                else:
                    self.dit_parts_classifier = nn.ModuleList(
                        [BNClassifier(512, self.num_classes) for _ in range(self.parts_num)])
            print(f"🌟 [Diff-Feat] 设定步长 t={self.t_diff} | 自动推导加噪系数: Alpha={self.alpha_t:.5f}, Sigma={self.sigma_t:.5f}")
            # ==========================================
            # 🚀 [新增] DiT 专属的 文本-视觉交叉解码器
            # 用于让 Diff-Feat/ProFD 的文本提示去吸收 DiT 的纹理特征
            # ==========================================
            self.dit_context_decoder = ContextDecoder(
                transformer_width=256,
                transformer_heads=4,
                transformer_layers=1,  # DiT 只需要轻量级的一层融合即可
                visual_dim=512,
                dropout=0.1
            )

            # 可学习门控参数（控制提纯后的 DiT 局部特征注入比例）
            self.gamma_parts = nn.Parameter(torch.zeros(1))
            # ==========================================
            # 🚀 [新增] Cross-Attention 智能融合模块
            # ==========================================
            # batch_first=True 是必须的，因为你的维度是 [Batch, Seq_len, Dim]
            self.fusion_attn_768 = nn.MultiheadAttention(embed_dim=768, num_heads=8, batch_first=True)
            self.fusion_attn_512 = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
            self.fusion_attn_global = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)

            # 🚨 核心护城河：初始化为 0，防止刚开始训练时特征空间崩塌
            self.gamma_768 = nn.Parameter(torch.zeros(1))
            self.gamma_512 = nn.Parameter(torch.zeros(1))
            self.gamma_global = nn.Parameter(torch.zeros(1))

            # 满血版级联融合网络 (调参接口全开)
            self.deep_fusion_net = CascadedBiFusionNetwork(
                num_layers=cfg.model.bpbreid.diff_feat.shortcut_num_layers,  #shortcut_fusion网络堆叠层数N # 尝试 1, 2, 3
                embed_dim=512,
                strategy_a_alt=cfg.model.bpbreid.diff_feat.shortcut_strategy_a_alt,  # 如果 N 大于 3，建议设为 True
                strategy_b_drop=cfg.model.bpbreid.diff_feat.shortcut_strategy_b_drop,  # 维持 0.1 防过拟合
                strategy_c_late=cfg.model.bpbreid.diff_feat.shortcut_strategy_c_late,  # 如果 N 大于 3，可以设为 N-2
                expand_ratio=cfg.model.bpbreid.diff_feat.shortcut_expand_ratio,  #深度卷积块通道数的扩展比例
            )
            # 满血版级联融合网络 (调参接口全开)
            self.deep_fusion_net_768 = CascadedBiFusionNetwork(
                num_layers=cfg.model.bpbreid.diff_feat.shortcut_num_layers,  # shortcut_fusion网络堆叠层数N # 尝试 1, 2, 3
                embed_dim=768,
                strategy_a_alt=cfg.model.bpbreid.diff_feat.shortcut_strategy_a_alt,  # 如果 N 大于 3，建议设为 True
                strategy_b_drop=cfg.model.bpbreid.diff_feat.shortcut_strategy_b_drop,  # 维持 0.1 防过拟合
                strategy_c_late=cfg.model.bpbreid.diff_feat.shortcut_strategy_c_late,  # 如果 N 大于 3，可以设为 N-2
                expand_ratio=cfg.model.bpbreid.diff_feat.shortcut_expand_ratio,
            )
        # self.parts_num 通常是 8 (eight) 或 5 (five_v)
        # 为每个局部特征准备一个 512 -> 1 的降维打分器
        if getattr(self, 'enable_diff_feat', False) and getattr(self, 'use_separate_classifier', False):
            self.IAI = nn.ModuleList([nn.Linear(1024, 1) for _ in range(self.parts_num)])
        else:
            self.IAI = nn.ModuleList([nn.Linear(512, 1) for _ in range(self.parts_num)])
        # 记得初始化权重，防止初期 Loss 震荡
        for m in self.IAI:
            nn.init.normal_(m.weight, std=0.001)
            nn.init.constant_(m.bias, 0)

        # ==========================================
        # 🚀 新增：实验性特征消融控制开关
        # ==========================================
        self.use_fused_for_context = getattr(cfg.model.bpbreid.diff_feat, 'use_fused_for_context', False)
        self.use_fused_for_pooling = getattr(cfg.model.bpbreid.diff_feat, 'use_fused_for_pooling', False)
        # 👇 补上用来控制 Mask 生成的开关
        self.use_fused_for_mask = getattr(cfg.model.bpbreid.diff_feat, 'use_fused_for_mask', True)

        # 🌟 [工程化注册] 读取系统配置，初始化自适应变分对称补偿网络
        preprocess_type = getattr(self.model_cfg.masks, 'preprocess', 'eight')
        # self.vae_compensator = SymmetricVariationalCompensator(
        #     embed_dim=self.dim_reduce_output,
        #     parts_num=self.parts_num,
        #     preprocess_type=preprocess_type
        # )
        # self.vae_compensator = MaskedFeatureCompensator(
        #     embed_dim=self.dim_reduce_output,
        #     num_heads=8, num_layers=2
        # )
        self.vae_compensator = MaskedFeatureCompensator(
            embed_dim=512,
            latent_dim=128,
            num_heads=8,
            num_layers=2,
            dropout=0.1,
            tau=0.07,
            free_bits=0.0005
        )

        # self.vae_compensator = MaskedFeatureCompensator(
        #     embed_dim=self.dim_reduce_output,
        #     num_heads=8, enc_layers=2
        # )
        self.crossgraph_compensator = CrossGraphMatchingCompensator(
            embed_dim=self.dim_reduce_output,
            num_heads=8, num_layers=2,parts_num=self.parts_num  # 🌟 动态挂载
        )
        self.if_parts_symmetric_vae = getattr(self.model_cfg, 'parts_symmetric_vae', False)
        self.if_parts_cross_compensator = getattr(self.model_cfg, 'parts_cross_compensator', False)
        # 🌟 全局开关：是否启用破局点二 (记忆检索增强的 MFE)
        self.use_memory_prompt = getattr(self.model_cfg, 'use_memory_prompt', False)
        self.UNIFY_VAE_TARGET = getattr(self.model_cfg, 'unify_vae_target', False)
        self.USE_PURE_AUXILIARY = getattr(self.model_cfg, 'use_pure_auxiliary', False)
        # ==========================================
        # 🚀 新增：自适应不确定性评估网络 (Uncertainty Gating Network)
        # 它的作用是：看着“原生特征”和“补偿特征”，打出一个 0~1 的信任分数
        # ==========================================
        self.uncertainty_estimator = nn.Sequential(
            nn.Linear(self.dim_reduce_output * 2, self.dim_reduce_output // 2),
            nn.LayerNorm(self.dim_reduce_output // 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim_reduce_output // 2, 1),
            nn.Sigmoid()  # 强制输出 0~1 的置信度
        )

        # # ==========================================================
        # # 🚀 隐式拓扑代理模块 (Implicit Proxy Module)
        # # ==========================================================
        # # 1. 代理 Query 嵌入：形状为 [1, 局部部位数, 特征维度]
        # spatial_dim = 768  # ViT-B 的特征空间维度是 768
        # self.proxy_embed = nn.Embedding(self.parts_num, spatial_dim).weight
        # # 2. 挂载你自定义的、能返回注意力权重的 TransformerDecoder
        # # 🚨 修复 1：使用新的类名 ProxyTransformerDecoderLayer
        # # 🚨 修复 2：参数名是 dim_feedforward，不是 dim_forward！
        # proxy_decoder_layer = ProxyTransformerDecoderLayer(
        #     d_model=spatial_dim, nhead=8, dim_feedforward=2048, dropout=0.1
        # )
        #
        # # 🚨 修复 3：使用新的类名 ProxyTransformerDecoder
        # self.proxy_decoder = ProxyTransformerDecoder(proxy_decoder_layer, num_layers=2)
        # # 3. 挂载 PVM 模块 (假设你也已经 import 了 PVM_Sem_Pos)
        # # self.pvm = PVM_Sem_Pos(feat_dim=spatial_dim, hidden_dim=512)

        # #== == == == == == == == == == == == == == == == == == == == == == == == == == == == ==
        # # 🚀 文本驱动的隐式拓扑代理模块 (Text-Driven Proxy Module)
        # # ==========================================================
        # # 1. 维度对齐桥梁：CLIP文本输出是 512 维，ViT视觉输出是 768 维。
        # # 我们必须用一个线性层把 512 维文本提示升维到 768 维，才能在视觉空间寻址。
        # self.text_to_vision_proj = nn.Linear(512, 768)
        # # 2. 挂载代理 Decoder，强制设定输入/输出均为 768 维
        # proxy_decoder_layer = ProxyTransformerDecoderLayer(
        #     d_model=768,
        #     nhead=8,
        #     dim_feedforward=2048,
        #     dropout=0.1
        # )
        # self.proxy_decoder = ProxyTransformerDecoder(proxy_decoder_layer, num_layers=2)

        # ==========================================================
        # 🚀 A/B 开关：纯文本直驱代理 vs 原基线 ContextDecoder
        # ==========================================================
        self.use_part_proxy = cfg.model.bpbreid.use_part_proxy

        if self.use_part_proxy:
            print("🚀 [Architecture] Using Text-Driven Proxy Pooling (Isolated)")
            self.text_to_vision_proj = nn.Linear(512, 768)
            proxy_decoder_layer = ProxyTransformerDecoderLayer(d_model=768, nhead=8, dim_feedforward=2048, dropout=0.1)
            self.proxy_decoder = ProxyTransformerDecoder(proxy_decoder_layer, num_layers=2)
        else:
            print("🐢 [Architecture] Using Baseline ContextDecoder (ProFD)")
            self.context_decoder = ContextDecoder(transformer_width=256, transformer_heads=4, transformer_layers=3,
                                                  visual_dim=512, dropout=0.1)
        self.use_part_proxy_attn_only = getattr(self.model_cfg, 'use_part_proxy_attn_only', False)
        # 👇 新增：读取并保存 VAE 的两个核心 Loss 权重，用于推理期的合法性校验
        self.vae_recon_weight = cfg.loss.get('vae_recon_weight', 0.0) if hasattr(cfg, 'loss') else 0.0
        self.vae_kl_weight = cfg.loss.get('vae_kl_weight', 0.0) if hasattr(cfg, 'loss') else 0.0

        self.use_adaptive_soft_gate = bool(getattr(self.model_cfg, "use_adaptive_soft_gate", False))
        self.gate_abs_ceil = float(getattr(self.model_cfg, "gate_abs_ceil", 0.55))
        self.gate_max_alpha = float(getattr(self.model_cfg, "gate_max_alpha", 0.5))
        self.raw_branch_drop_prob = float(getattr(self.model_cfg, "raw_branch_drop_prob", 0.15))
        self.gate_active = True  # 由 Engine 按 gate_start_epoch 动态控制

        if self.use_adaptive_soft_gate:
            self.gate_tau_rel = nn.Parameter(torch.tensor(-0.8))  # 可学习图内相对阈值
            self.gate_temp = nn.Parameter(torch.tensor(0.2))  # 可学习平滑温度


        self.pmfc_replace_mode = str(getattr(self.model_cfg, "pmfc_replace_mode", "off")).strip().lower()
        self.use_vae_text_prior = bool(getattr(self.model_cfg, 'use_vae_text_prior', True))
        vae_pretrain_cfg = str(getattr(self.model_cfg, "vae_pretrain_ckpt", "off"))
        self.vae_compensator.load_pretrained(explicit_path=vae_pretrain_cfg, strict=False)
    # def forward(self, x=None, cam_label=None, view_label=None, external_parts_masks=None):
    # 增加 pids=None, memory_bank=None
    def forward(self, x, get_image=False, cam_label=None, view_label=None, external_parts_masks=None, pids=None,
                memory_bank=None, part_memory_bank=None):
        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x)
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(
                x.shape[0], -1)
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1)
            img_feature_proj = image_features_proj[0]


        elif self.model_name == 'ViT-B-16':

            # 优雅的接口式修改：只有当模型真正初始化了该属性（即开启了 SIE 配置）时才执行

            if hasattr(self, 'sie_embed'):


                if cam_label != None and view_label != None and self.cam_num > 0 and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label * self.view_num + view_label]

                elif cam_label != None and self.cam_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[cam_label]

                elif view_label != None and self.view_num > 0:
                    cv_embed = self.sie_coe * self.sie_embed[view_label]
                else:
                    cv_embed = None
                # ==========================================
                # 🚀 补丁：挤掉多余的维度，[64, 1, 768] -> [64, 768]
                # ==========================================
                if cv_embed is not None:
                    cv_embed = cv_embed.squeeze(1)
                # import pdb
                # pdb.set_trace()
            else:
                # 配置中未开启该功能，安全熔断
                cv_embed = None
            # import pdb
            # pdb.set_trace()
            #Global spatial_features
            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed)
            spatial_features = image_features @ self.visual_projector
            # spatial_features = image_features
            spatial_features = spatial_features[:, 1:, :]
            spatial_image_features_proj = image_features_proj[:, 1:, :]
            N, _, _ = spatial_features.shape
            # ==========================================
            # 🚀 核心解耦 1：备份纯正的 CLIP 特征 (不受任何 DiT 污染)
            # ==========================================
            pure_spatial_clip_features = spatial_features.clone()
            pure_spatial_image_features_proj = spatial_image_features_proj.clone()

            global_embeddings = image_features_proj[:, 0]

            # # --- 回退到 100% 原生的 ProFD 基线逻辑 ---
            # pose_prompts = self.pose_prompt_learner()
            #
            # # 因为修改后的 PromptLearnerPose 返回的是 4D，基线需要 3D，这里做个降维
            # if pose_prompts.dim() == 4:
            #     pose_prompts = pose_prompts.squeeze(0)  # [1, 6, 77, 512] -> [6, 77, 512]
            #
            # prompt_embs = self.text_encoder(pose_prompts, self.pose_prompt_learner.tokenized_prompts)
            # prompt_embs = prompt_embs.unsqueeze(0).expand(N, -1, -1)  # 恢复正确的 Batch N
            #
            # # --- 统一送入后续解码器（后续代码不变） ---
            # prompt_embs = self.prompt_encoder(prompt_embs)
            # # # ==========================================
            # # # 🚀 核心解耦 2：文本增强必须使用纯净版 CLIP，防止语义崩塌
            # # ==========================================
            # # 🚀 消融实验 对应解耦2：Context Decoder 用纯净版还是融合版？
            # # ==========================================
            # # 如果开关为 True，用 DiT 融合后的特征；否则用纯净 CLIP 特征
            # ctx_vis_feat =  pure_spatial_image_features_proj
            # prompt_embs = self.context_decoder(prompt_embs, ctx_vis_feat)
            # norm_prompt_embs = prompt_embs / prompt_embs.norm(dim=-1, keepdim=True)
            # # 🚀 消融实验 ：算 Mask 用纯净版还是融合版？
            # # ==========================================
            # # 如果开关为 True，用融合了 DiT 的特征；否则用原生的纯净 CLIP 特征
            # mask_vis_feat = spatial_image_features_proj if getattr(self, 'use_fused_for_mask',True) else pure_spatial_image_features_proj
            # # 用选择好的特征去做归一化
            # norm_image_features_proj = mask_vis_feat / mask_vis_feat.norm(dim=-1, keepdim=True)
            #
            # # 算相似度得到像素级分类得分 (Mask)
            # pixels_cls_scores = (torch.matmul(norm_image_features_proj, norm_prompt_embs.permute(0, 2, 1)) * 5).permute(0, 2, 1).reshape(N, self.parts_num + 1, self.h_resolution, self.w_resolution)
            #
            #
            # upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32], mode='bilinear',
            #                                          align_corners=True)
            # pixels_parts_probabilities = F.softmax(pixels_cls_scores, dim=1)

            # ==========================================================
            # 🚀 获取未经污染的纯净文本 Prompt
            # ==========================================================
            pose_prompts = self.pose_prompt_learner()
            # # 因为修改后的 PromptLearnerPose 返回的是 4D，基线需要 3D，这里做个降维
            if pose_prompts.dim() == 4:
                pose_prompts = pose_prompts.squeeze(0)  # [1, 6, 77, 512] -> [6, 77, 512]
            pure_prompt_embs = self.text_encoder(pose_prompts, self.pose_prompt_learner.tokenized_prompts).unsqueeze(
                0).expand(N, -1, -1)
            pure_prompt_embs = self.prompt_encoder(pure_prompt_embs)

            proxy_distill_loss = torch.tensor(0.0, device=x.device)

            # ==========================================================
            # 🔀 架构分支开始
            # ==========================================================
            if getattr(self, 'use_part_proxy', False):



                # ##分支 A， Version 0
                # # ----------------------------------------------------
                # part_text_prompts = pure_prompt_embs[:, 1:, :]  # [N, K, 512] 去掉背景
                # # part_text_prompts = pure_prompt_embs[:, :, :]  # [N, K+1, 512] 先保留0位的背景
                # prompt_embs = pure_prompt_embs
                # # 准备视觉 Key/Value
                # # spatial_features 此时为 [N, L, 768]，转换为 [L, N, 768]
                # decoder_kv = spatial_features.permute(1, 0, 2)
                #
                # # 文本 Query 升维对齐 [K, N, 768]
                # proxy_queries = self.text_to_vision_proj(part_text_prompts).permute(1, 0, 2)
                #
                # # 纯文本直推抓取
                # proxy_features, proxy_attn = self.proxy_decoder(
                #     tgt=proxy_queries,
                #     memory=decoder_kv,
                #     query_pos=proxy_queries
                # )
                # proxy_features = proxy_features.permute(1, 0, 2)  # [N, K, 768]
                # parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features)  # [N, K, 512]
                # # parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features)[:,1:]  # [N, K, 512]
                # # 构造伪掩码以兼容基线后续的图表输出
                # parts_masks = proxy_attn.view(N, self.parts_num, self.h_resolution, self.w_resolution)
                # # pixels_parts_probabilities = torch.zeros(N, self.parts_num + 1, self.h_resolution, self.w_resolution,
                # #                                          device=x.device)
                # # pixels_parts_probabilities[:, 1:] = parts_masks
                # # 显式生成背景掩码：假设背景 = 1 - 所有部位权重的最大值
                # # 这是最稳妥的做法，能确保整个空间概率和为 1
                # background_masks = 1.0 - parts_masks.max(dim=1)[0]
                # background_masks = background_masks.clamp(min=0.0)  # 修正数值稳定性
                # # 填充 pixels_parts_probabilities [N, K+1, H, W]
                # pixels_parts_probabilities = torch.cat([
                #     background_masks.unsqueeze(1),
                #     parts_masks
                # ], dim=1)
                # # pixels_parts_probabilities = proxy_attn.view(N, self.parts_num+1, self.h_resolution, self.w_resolution)
                # # parts_masks = pixels_parts_probabilities[:, 1:]
                # # proxy_attn = proxy_attn[:,1:]
                # # background_masks = pixels_parts_probabilities[:,0]
                # pixels_cls_scores = pixels_parts_probabilities
                # if self.upsample:
                #     upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32], mode='bilinear',
                #                                                            align_corners=True)
                # # 🌟 可见性感知蒸馏 (Visibility-Aware Distillation)
                # if self.training and external_parts_masks is not None:
                #     resized_masks = F.interpolate(external_parts_masks.float(),
                #                                   size=(self.h_resolution, self.w_resolution), mode='bilinear',
                #                                   align_corners=False)
                #     part_maps = resized_masks.argmax(dim=1)
                #     target_masks = torch.zeros(N, self.parts_num, self.h_resolution, self.w_resolution, device=x.device)
                #     for p in range(self.parts_num):
                #         target_masks[:, p] = (part_maps == (p + 1)).float()
                #
                #     target_attn = target_masks.flatten(2)
                #     visible_parts = (target_attn.sum(dim=-1) > 0).float()  # [N, K] 排除全0遮挡部位
                #     target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)
                #
                #     pred_log_attn = torch.log(proxy_attn.clamp(min=1e-8))
                #     # from IPython import embed;embed();quit()
                #     kl_loss = F.kl_div(pred_log_attn, target_attn, reduction='none').sum(dim=-1)
                #     valid_loss = kl_loss * visible_parts
                #     proxy_distill_loss = (valid_loss.sum() / visible_parts.sum().clamp(min=1.0)) * 2.0


                # # ----------------------------------------------------
                # # 分支 A version 1：我们的创新 -> 纯文本直驱代理 (系统性软化对齐微调)
                # # ----------------------------------------------------
                # # ----------------------------------------------------
                # part_text_prompts = pure_prompt_embs[:, 1:, :]  # [N, K, 512] 去掉背景
                # # part_text_prompts = pure_prompt_embs[:, :, :]  # [N, K+1, 512] 先保留0位的背景
                # prompt_embs = pure_prompt_embs
                # # 准备视觉 Key/Value
                # # spatial_features 此时为 [N, L, 768]，转换为 [L, N, 768]
                # decoder_kv = spatial_features.permute(1, 0, 2)
                #
                # # 文本 Query 升维对齐 [K, N, 768]
                # proxy_queries = self.text_to_vision_proj(part_text_prompts).permute(1, 0, 2)
                #
                # # 纯文本直推抓取
                # proxy_features, proxy_attn = self.proxy_decoder(
                #     tgt=proxy_queries,
                #     memory=decoder_kv,
                #     query_pos=proxy_queries
                # )
                # # ... (前文 proxy_features, proxy_attn = self.proxy_decoder 计算保持不变) ...
                # proxy_features = proxy_features.permute(1, 0, 2)
                # parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features)
                # # 🚨 核心优化开始：不要直接把 proxy_attn 塞给 parts_masks！
                # # proxy_attn 原始维度是 [N, 8, 128]，代表 8 个部位在一维序列 128 上的吸附概率
                # # 我们先把它还原到二维空间 [N, 8, 16, 8]
                # raw_spatial_attn = proxy_attn.view(N, self.parts_num, self.h_resolution, self.w_resolution)
                # # 💡 模仿基线：在部位维度(dim=1)再做一次平滑或尺度缩放，强制每个像素点上的 8 个部位形成平滑竞争
                # # 乘个系数(例如 2.0~5.0)可以调节边界的锐利度，这里用 F.softmax 让它变成连续的软概率
                # # 为了给背景留出空间，我们给部位维度拼一个全 0 或均值的背景占位 Logits
                # bg_logits = torch.zeros(N, 1, self.h_resolution, self.w_resolution, device=x.device)
                # compete_logits = torch.cat([bg_logits, raw_spatial_attn * 5.0], dim=1)  # [N, 9, 16, 8]
                # # 🌟 像基线一样，在通道维度(部位维度 dim=1)做 Softmax！
                # pixels_parts_probabilities = F.softmax(compete_logits, dim=1)  # [N, 9, 16, 8]
                # # 完美剥离平滑的背景和部位掩码
                # background_masks = pixels_parts_probabilities[:, 0]
                # parts_masks = pixels_parts_probabilities[:, 1:]
                # pixels_cls_scores = pixels_parts_probabilities  # 完美的基线兼容占位
                # if self.upsample:
                #     upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32], mode='bilinear',
                #                                                            align_corners=True)
                # # 🌟 可见性感知蒸馏 (Visibility-Aware Distillation)
                # if self.training and external_parts_masks is not None:
                #     resized_masks = F.interpolate(external_parts_masks.float(),
                #                                   size=(self.h_resolution, self.w_resolution), mode='bilinear',
                #                                   align_corners=False)
                #     part_maps = resized_masks.argmax(dim=1)
                #     target_masks = torch.zeros(N, self.parts_num, self.h_resolution, self.w_resolution, device=x.device)
                #     for p in range(self.parts_num):
                #         target_masks[:, p] = (part_maps == (p + 1)).float()
                #
                #     target_attn = target_masks.flatten(2)
                #     visible_parts = (target_attn.sum(dim=-1) > 0).float()  # [N, K] 排除全0遮挡部位
                #     target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)
                #
                #     pred_log_attn = torch.log(proxy_attn.clamp(min=1e-8))
                #     # from IPython import embed;embed();quit()
                #     kl_loss = F.kl_div(pred_log_attn, target_attn, reduction='none').sum(dim=-1)
                #     valid_loss = kl_loss * visible_parts
                #     proxy_distill_loss = (valid_loss.sum() / visible_parts.sum().clamp(min=1.0)) * 2.0

                # # ----------------------------------------------------
                # # 🌟 分支 A version 2：8+1 显式代理寻址+类别维度重归一化
                # # ----------------------------------------------------
                # # 🚨 不再切片！保留第 0 位的背景，让它一起参与 128 个 Patch 的吸附； 类别维度重归一化
                # # ----------------------------------------------------
                # part_text_prompts = pure_prompt_embs  # [N, 9, 512] 包含背景
                # decoder_kv = spatial_features.permute(1, 0, 2)  # [L, N, 768]
                # proxy_queries = self.text_to_vision_proj(part_text_prompts).permute(1, 0, 2)  # [9, N, 768]
                #
                # # 🚨 注意：为了拿到未被 128 锁死的原始 Logits，我们需要一个微小的改动：
                # # 如果你的 proxy_decoder 内部最后一行是 Softmax，
                # # 更好的做法是在计算 pixels_cls_scores 时，使用双向点乘或缩放系数，让它在类别上形成竞争。
                # proxy_features, proxy_attn = self.proxy_decoder(
                #     tgt=torch.zeros_like(proxy_queries),
                #     memory=decoder_kv,
                #     query_pos=proxy_queries
                # )
                #
                # proxy_features = proxy_features.permute(1, 0, 2)  # [N, 9, 768]
                # # 提取 8 个局部身体部位特征给后面的分类器，背景特征[0]不送入部位降维层
                # parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features[:, 1:, :])  # [N, 8, 512]
                #
                # # 🚀 斩断漏洞：重塑空间并引入缩放因子，在类别维度(dim=1)进行重归一化！
                # raw_spatial_logits = proxy_attn.view(N, self.parts_num + 1, self.h_resolution, self.w_resolution)
                #
                # # 像基线一样，乘以 5.0 扩大边界对比度，然后强制在部位维度（dim=1）做类别 Softmax！
                # pixels_parts_probabilities = F.softmax(raw_spatial_logits * 5.0, dim=1)  # [N, 9, 16, 8]
                #
                # # 此时，pixels_parts_probabilities 在 dim=1 上的求和严格等于 1，完全符合基线分类标准！
                # background_masks = pixels_parts_probabilities[:, 0]
                # parts_masks = pixels_parts_probabilities[:, 1:]
                # # parts_masks = F.softmax(raw_spatial_logits[:, 1:] * 5.0, dim=-1)
                #
                # pixels_cls_scores = pixels_parts_probabilities  # 完美的基线兼容占位
                # if self.upsample:
                #     upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32], mode='bilinear',
                #                                                            align_corners=True)
                # # --- 随后的可见性感知蒸馏代码（针对 8 个部位的空间对齐） ---
                # if self.training and external_parts_masks is not None:
                #     resized_masks = F.interpolate(external_parts_masks.float(),
                #                                   size=(self.h_resolution, self.w_resolution), mode='bilinear',
                #                                   align_corners=False)
                #     part_maps = resized_masks.argmax(dim=1)
                #     target_masks = torch.zeros(N, self.parts_num, self.h_resolution, self.w_resolution, device=x.device)
                #     for p in range(self.parts_num):
                #         target_masks[:, p] = (part_maps == (p + 1)).float()
                #     target_attn = target_masks.flatten(2)
                #     visible_parts = (target_attn.sum(dim=-1) > 0).float()
                #     target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)
                #     # 🚨 蒸馏对齐：这里提取部位在空间上的对数概率分布，必须使用我们在 dim=1 重归一化后的 parts_masks
                #     pred_log_attn = torch.log(parts_masks.flatten(2).clamp(min=1e-8))
                #     kl_loss = F.kl_div(pred_log_attn, target_attn, reduction='none').sum(dim=-1)
                #     proxy_distill_loss = ((kl_loss * visible_parts).sum() / visible_parts.sum().clamp(min=1.0)) * 2.0
                #     # # ----------------------------------------------------
                #     # # 🚨 蒸馏对齐科学修正：手动实现空间对齐损失 (消除负数炸弹),因为9类别分类logits并softmax但最后只看后8位，加起来不能归一，所以散度计算出现负数（按数学定义原本散度必须非负）
                #     # # ----------------------------------------------------
                #     # # parts_masks 维度: [N, 8, H, W] -> flatten(2) -> [N, 8, L]
                #     # pred_attn = parts_masks.flatten(2)  # 此时是 dim=1 归一化后的连续概率分布
                #     # # target_attn 维度: [N, 8, L]，且在 dim=-1 (空间维度) 已经除以了 sum 归一化
                #     # # 我们希望 pred_attn 在 target_attn 有值的地方权重越高越好
                #     # # 🚨 抛弃容易产生负数的 F.kl_div，改用稳定、绝对非负的负对数似然/互熵形式：
                #     # # 对预测的概率做空间方向上的对数映射
                #     # # clamp(min=1e-8) 绝对防止 log(0) 产生 NaN
                #     # eps = 1e-8
                #     # # 核心数学对齐：用 target 分布去加权惩罚预测分布的对数
                #     # # 这样不论维度怎么错位，其结果在数学上都是 >= 0 的！
                #     # cross_entropy_per_part = - (target_attn * torch.log(pred_attn + eps)).sum(dim=-1)  # [N, 8]
                #     # # 配合你的可见性感知，只给露出来的部位算 Loss
                #     # valid_loss = cross_entropy_per_part * visible_parts
                #     # proxy_distill_loss = (valid_loss.sum() / visible_parts.sum().clamp(min=1.0)) * 2.0

                # # # ----------------------------------------------------
                # # # 🌟 方案二修正：分支 A version 3：8 部位显式代理寻址+ 显式背景竞争重归一化
                # # 🌟 终极完备架构：部位分类(dim=1) 与 空间寻馏(dim=-1) 彻底解耦
                # # ----------------------------------------------------
                # part_text_prompts = pure_prompt_embs[:, 1:, :]  # [N, 8, 512] 严格不含背景
                # decoder_kv = spatial_features.permute(1, 0, 2)
                # proxy_queries = self.text_to_vision_proj(part_text_prompts).permute(1, 0, 2)
                #
                # # 1. 我们的核心特征抓取提取
                # proxy_features, proxy_attn = self.proxy_decoder(
                #     tgt=torch.zeros_like(proxy_queries),
                #     memory=decoder_kv,
                #     query_pos=proxy_queries
                # )
                # proxy_features = proxy_features.permute(1, 0, 2)
                # parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features)
                #
                # # 2. 🌟 支路一：软化部位类别分类（对齐基线损失，拯救Market-1501）
                # # 拿到 8 个部位的空间特征分布 [N, 8, 16, 8]
                # raw_spatial_attn = proxy_attn.view(N, self.parts_num, self.h_resolution, self.w_resolution)
                # bg_logits = torch.zeros(N, 1, self.h_resolution, self.w_resolution, device=x.device)
                #
                # # 软化拼接：使用基线原本的部位分类流形逻辑
                # compete_logits = torch.cat([bg_logits, raw_spatial_attn * 5.0], dim=1)  # [N, 9, 16, 8]
                # pixels_parts_probabilities = F.softmax(compete_logits, dim=1)  # 在部位类别维度归一化
                #
                # background_masks = pixels_parts_probabilities[:, 0]
                # parts_masks = pixels_parts_probabilities[:, 1:]
                #
                # pixels_cls_scores = pixels_parts_probabilities  # 完全无瑕疵地输送给原网络的像素分类损失(ppl)
                #
                # if self.upsample:
                #     upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32],
                #                                                            mode='bilinear', align_corners=True)
                #
                # # 3. 🌟 支路二：空间对齐蒸馏（由于两端皆在空间上归一化，绝对不会出负数）
                # if self.training and external_parts_masks is not None:
                #     resized_masks = F.interpolate(external_parts_masks.float(),
                #                                   size=(self.h_resolution, self.w_resolution), mode='bilinear',
                #                                   align_corners=False)
                #     part_maps = resized_masks.argmax(dim=1)
                #     target_masks = torch.zeros(N, self.parts_num, self.h_resolution, self.w_resolution,
                #                                device=x.device)
                #     for p in range(self.parts_num):
                #         target_masks[:, p] = (part_maps == (p + 1)).float()
                #
                #     # 🎯 目标端：在一维空间上展平并归一化（各部位内部求和为1）
                #     target_attn = target_masks.flatten(2)
                #     target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)
                #
                #     # 🎯 预测端：直接使用 proxy_decoder 产出的、天生在最后一维空间上做过归一化的权重！
                #     # proxy_attn 维度本就是 [N, 8, 128]，且它天生就是空间自注意力的概率分布
                #     # 这样它的归一化方向和 target_attn 完美对齐
                #     pred_log_attn = torch.log(proxy_attn.clamp(min=1e-8))
                #
                #     # 两个空间概率分布计算相对熵，数学上严格非负！
                #     kl_loss = F.kl_div(pred_log_attn, target_attn, reduction='none').sum(dim=-1)
                #     visible_parts = (target_attn.sum(dim=-1) > 0).float()
                #     proxy_distill_loss = ((kl_loss * visible_parts).sum() / visible_parts.sum().clamp(
                #         min=1.0)) * 2.0

                prompt_embs = pure_prompt_embs
                # ----------------------------------------------------
                # 🌟 分支 A version 4, 终极完备架构：类别Logits解耦 与 残差文本直驱（既要又要完全体）
                # ----------------------------------------------------
                part_text_prompts = pure_prompt_embs[:, 1:, :]  # [N, 8, 512] 严格不含背景
                decoder_kv = spatial_features.permute(1, 0, 2)
                proxy_queries = self.text_to_vision_proj(part_text_prompts).permute(1, 0, 2)  # [8, N, 768]

                # 💡 科学微调 1：不要使用全零！直接将文本 Query 作为初始 tgt 输入，实现高维空间残差学习
                proxy_features, proxy_attn = self.proxy_decoder(
                    tgt=proxy_queries,  # 🚀 从 zeros_like 改为 proxy_queries！
                    memory=decoder_kv,
                    query_pos=proxy_queries
                )
                proxy_features = proxy_features.permute(1, 0, 2)


                # 2. 支路一：软化部位类别分类
                raw_spatial_attn = proxy_attn.view(N, self.parts_num, self.h_resolution, self.w_resolution)
                bg_logits = torch.zeros(N, 1, self.h_resolution, self.w_resolution, device=x.device)

                # 🚀 科学微调 2：这里算出的 compete_logits 保持为原始未归一化的 Logits 分数！
                compete_logits = torch.cat([bg_logits, raw_spatial_attn * 5.0], dim=1)  # [N, 9, 16, 8]

                # 丢给原本分割网络生成 Mask 的，必须是经过 Softmax 的平滑概率图
                pixels_parts_probabilities = F.softmax(compete_logits, dim=1)
                background_masks = pixels_parts_probabilities[:, 0]
                parts_masks = pixels_parts_probabilities[:, 1:]

                # 🚨 终极漏洞修复：把原始未经过归一化的 Logits 送给基线 ppl 损失，不要送过 Softmax 的概率！
                pixels_cls_scores = compete_logits  # 🚀 修复它，回归真实的 Logits 空间

                if self.upsample:
                    upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32],
                                                                           mode='bilinear', align_corners=True)
                if getattr(self, 'use_part_proxy_attn_only', False):
                    # from IPython import embed;embed();quit()
                    # 3. 🌟 终极杀招：用代理生成的顶级 Mask，去执行基线原汁原味的加权池化！
                    spatial_features_2d = spatial_features.permute(0, 2, 1).reshape(N, -1, self.h_resolution,
                                                                                    self.w_resolution)
                    parts_embeddings = self.parts_attention_pooling_head(spatial_features_2d, parts_masks)
                    parts_embeddings = self.parts_after_pooling_dim_reduce(parts_embeddings)  # 100% 对齐基线的视觉特征提取！
                else:
                    parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features)
                # 3. 支路二：空间对齐蒸馏（不受任何分类交叉维度影响）
                if self.training and external_parts_masks is not None:
                    resized_masks = F.interpolate(external_parts_masks.float(),
                                                  size=(self.h_resolution, self.w_resolution), mode='bilinear',
                                                  align_corners=False)
                    part_maps = resized_masks.argmax(dim=1)
                    target_masks = torch.zeros(N, self.parts_num, self.h_resolution, self.w_resolution,
                                               device=x.device)
                    for p in range(self.parts_num):
                        target_masks[:, p] = (part_maps == (p + 1)).float()

                    target_attn = target_masks.flatten(2)
                    target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)

                    pred_log_attn = torch.log(proxy_attn.clamp(min=1e-8))

                    kl_loss = F.kl_div(pred_log_attn, target_attn, reduction='none').sum(dim=-1)
                    visible_parts = (target_attn.sum(dim=-1) > 0).float()
                    proxy_distill_loss = ((kl_loss * visible_parts).sum() / visible_parts.sum().clamp(
                        min=1.0)) * 2.0


            else:
                # ----------------------------------------------------
                # 分支 B：原生基线 (ProFD) -> ContextDecoder 混合池化
                # ----------------------------------------------------
                prompt_embs = self.context_decoder(pure_prompt_embs, spatial_image_features_proj)

                norm_prompt_embs = prompt_embs / prompt_embs.norm(dim=-1, keepdim=True)
                norm_image_features_proj = spatial_image_features_proj / spatial_image_features_proj.norm(dim=-1,
                                                                                                          keepdim=True)
                pixels_cls_scores = (
                            torch.matmul(norm_image_features_proj, norm_prompt_embs.permute(0, 2, 1)) * 5).permute(0, 2,
                                                                                                                   1).reshape(
                    N, self.parts_num + 1, self.h_resolution, self.w_resolution)

                if self.upsample:
                    upsample_pixels_cls_scores = nn.functional.interpolate(pixels_cls_scores, [64, 32], mode='bilinear',
                                                                           align_corners=True)

                pixels_parts_probabilities = F.softmax(pixels_cls_scores, dim=1)
                parts_masks = pixels_parts_probabilities[:, 1:]

                # 基线所需的池化逻辑
                spatial_features_2d = spatial_features.permute(0, 2, 1).reshape(N, -1, self.h_resolution,
                                                                                self.w_resolution)
                parts_embeddings = self.parts_attention_pooling_head(spatial_features_2d, parts_masks)
                parts_embeddings = self.parts_after_pooling_dim_reduce(parts_embeddings)

        # 为了兼容前后分支对 spatial_features 格式的要求，确保为公共部分转回 2D
        spatial_features = spatial_features.permute(0, 2, 1).reshape(N, -1, self.h_resolution,
                                                                             self.w_resolution)
        background_masks = pixels_parts_probabilities[:, 0]

        # parts_masks = pixels_parts_probabilities[:, 1:]

        foreground_masks = parts_masks.max(dim=1)[0]
        global_masks = torch.ones_like(foreground_masks)

        # if external_parts_masks is not None:
        #     # hard masking
        #     external_parts_masks = nn.functional.interpolate(external_parts_masks, (16, 8), mode='bilinear',
        #                                                            align_corners=True)

        # Parts visibility
        if (self.training and self.training_binary_visibility_score) or (not self.training and self.testing_binary_visibility_score):
            pixels_parts_predictions = pixels_parts_probabilities.argmax(dim=1)  # [N, Hf, Wf]
            pixels_parts_predictions_one_hot = F.one_hot(pixels_parts_predictions, self.parts_num + 1).permute(0, 3, 1, 2)  # [N, K+1, Hf, Wf]
            parts_visibility = pixels_parts_predictions_one_hot.amax(dim=(2, 3)).to(torch.bool)  # [N, K+1]
        else:
            parts_visibility = pixels_parts_probabilities.amax(dim=(2, 3))  # [N, K+1]

        background_visibility = parts_visibility[:, 0]  # [N]
        foreground_visibility = parts_visibility.amax(dim=1)  # [N]
        parts_visibility = parts_visibility[:, 1:]  # [N, K]
        concat_parts_visibility = foreground_visibility
        global_visibility = torch.ones_like(foreground_visibility)  # [N]

        # ==========================================
        # 🚀 核心解耦 3：用极其精准的 Mask，去截取 100% 纯净的 CLIP 空间特征！
        # ==========================================
        # 抛弃被污染的 spatial_features，使用我们备份的 pure_spatial_clip_features
        # ==========================================
        # 🚀 消融实验 对应解耦3：最终 Pooling 截取用纯净版还是融合版？
        # ==========================================
        # 如果开关为 True，用被 DiT 融合/污染的 768维特征；否则用纯净的 CLIP 768维特征
        pool_vis_feat = spatial_features if self.use_fused_for_pooling else pure_spatial_clip_features
        # from IPython import embed;embed();quit()
        # 维度转换
        pool_vis_feat = pool_vis_feat.permute(0, 2, 1).reshape(N, -1, self.h_resolution, self.w_resolution)
        # Foreground and background embeddings
        foreground_embeddings = self.foreground_attention_pooling_head(pool_vis_feat,foreground_masks.unsqueeze(1)).flatten(1,                                                                                                        2)  # [N, D]
        background_embeddings = self.background_attention_pooling_head(pool_vis_feat,background_masks.unsqueeze(1)).flatten(1,2)  # [N, D]
        # # Part features
        # parts_embeddings = self.parts_attention_pooling_head(pool_vis_feat, parts_masks)  # [N, K, D]

        # ==========================================================
        # 🚀 终极版：文本驱动的跨注意力池化 (Text-Driven Proxy Pooling)
        # 抛弃随机 Embedding，抛弃 PVM，用 CLIP 文本特征直接智能抓取视觉特征！
        # ==========================================================

        # # 1. 准备视觉 Key/Value [SequenceLength, BatchSize, EmbedDim]
        # # pool_vis_feat 维度: [N, 768, H, W]
        # N, C_vis, H, W = pool_vis_feat.shape
        # decoder_kv = pool_vis_feat.flatten(2).permute(2, 0, 1)  # [H*W, N, 768]
        # # 2. 提取真正的文本先验！
        # # 原网络的 prompt_embs 维度是 [N, parts_num + 1, 512]
        # # 我们切片去掉第 0 个 global 描述，只保留局部部位描述 -> [N, parts_num, 512]
        # part_text_prompts = prompt_embs[:, 1:, :]
        # # 3. 升维对齐并转置为 [parts_num, N, 768] 供 Transformer 消费
        # proxy_queries = self.text_to_vision_proj(part_text_prompts).permute(1, 0, 2)
        # # 4. 文本驱动抓取！(将文本特征直接当做寻址 Query)
        # prototype = torch.zeros_like(proxy_queries)
        # # proxy_features 维度: [parts_num, N, 768]
        # # proxy_attn 维度: [N, parts_num, H*W] (自动生成的交叉注意力权重)
        # proxy_features, proxy_attn = self.proxy_decoder(
        #     tgt=prototype,
        #     memory=decoder_kv,
        #     query_pos=proxy_queries
        # )
        # # 5. 换回 BatchFirst 顺序 -> [N, parts_num, 768]
        # proxy_features = proxy_features.permute(1, 0, 2)
        # # 6. 完美对接后续模块：直接使用官方的降维层，把 768 压回 512
        # # 我们彻底不再需要 PVM！因为是拿文本找视觉，第 i 个特征就是第 i 个文本描述的身体部位！
        # parts_embeddings = self.parts_after_pooling_dim_reduce(proxy_features)  # [N, parts_num, 512]
        #
        # # # ==========================================================
        # # # 🌟 代理知识蒸馏 (Proxy Distillation) - 只在训练时规范边界
        # # # ==========================================================
        # # proxy_distill_loss = torch.tensor(0.0, device=x.device)
        #
        # # if self.training and external_parts_masks is not None:
        # #     # (a) 解析图下采样，与 ViT (16x8) 分辨率对齐
        # #     resized_masks = F.interpolate(
        # #         external_parts_masks.float(),
        # #         size=(H, W),
        # #         mode='bilinear',
        # #         align_corners=False
        # #     )
        # #     part_maps = resized_masks.argmax(dim=1)  # [N, H, W]
        # #
        # #     # (b) 生成部位的 One-hot Target 掩码
        # #     target_masks = torch.zeros(N, self.parts_num, H, W, device=x.device)
        # #     for p in range(self.parts_num):
        # #         target_masks[:, p] = (part_maps == (p + 1)).float()
        # #
        # #     target_attn = target_masks.flatten(2)  # [N, parts_num, H*W]
        # #
        # #     # (c) 安全归一化
        # #     target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)
        # #
        # #     # 🚨 修正上一轮的数学错误：proxy_attn 已经是 Softmax 概率了，不要再 log_softmax
        # #     # 直接使用 log，并加极小值防崩溃
        # #     pred_log_attn = torch.log(proxy_attn.clamp(min=1e-8))
        # #
        # #     # (d) KL 散度蒸馏 Loss
        # #     proxy_distill_loss = F.kl_div(pred_log_attn, target_attn, reduction='batchmean') * 2.0
        # # ==========================================================
        # # 🌟 代理知识蒸馏 (Visibility-Aware Proxy Distillation)
        # # 核心逻辑：只对可见部位进行对齐，遇到遮挡部位彻底放权！
        # # ==========================================================
        # proxy_distill_loss = torch.tensor(0.0, device=x.device)
        # if self.training and external_parts_masks is not None:
        #     # (a) 解析图下采样，与 ViT 分辨率对齐 (假设 H, W 为视觉特征的空间尺寸)
        #     resized_masks = F.interpolate(
        #         external_parts_masks.float(),
        #         size=(H, W),
        #         mode='bilinear',
        #         align_corners=False
        #     )
        #     part_maps = resized_masks.argmax(dim=1)  # [N, H, W]
        #
        #     # (b) 生成部位的 One-hot Target 掩码
        #     target_masks = torch.zeros(N, self.parts_num, H, W, device=x.device)
        #     for p in range(self.parts_num):
        #         target_masks[:, p] = (part_maps == (p + 1)).float()
        #
        #     target_attn = target_masks.flatten(2)  # [N, parts_num, H*W]
        #
        #     # 🚀 新增：可见性感知器 (Visibility Mask)
        #     # 统计每个样本、每个部位是否真的出现在了图片中 (像素数 > 0)
        #     # visible_parts 维度: [N, parts_num]，值为 1.0 (可见) 或 0.0 (遮挡)
        #     visible_parts = (target_attn.sum(dim=-1) > 0).float()
        #
        #     # (c) 安全归一化 (只对可见的 target 进行归一化，变成合法概率分布)
        #     # 即使全 0 加上 1e-6 也无所谓，因为下面会被 visible_parts 乘 0 抹掉
        #     target_attn = target_attn / (target_attn.sum(dim=-1, keepdim=True) + 1e-6)
        #
        #     # (d) 提取代理预测的对数概率
        #     pred_log_attn = torch.log(proxy_attn.clamp(min=1e-8))
        #
        #     # 🚀 核心改变：不直接 mean，而是使用 reduction='none' 算出每一个元素的 Loss
        #     # kl_loss 维度: [N, parts_num, H*W]
        #     kl_loss = F.kl_div(pred_log_attn, target_attn, reduction='none')
        #
        #     # 累加 H*W 维度，得到每个部位的 KL 散度: [N, parts_num]
        #     kl_loss_per_part = kl_loss.sum(dim=-1)
        #
        #     # 🚀 斩断脏梯度：只保留真实可见部位的 Loss，遮挡部位的 Loss 直接乘 0！
        #     valid_loss = kl_loss_per_part * visible_parts
        #
        #     # 计算平均 Loss 时，分母只除以实际可见的部位总数 (防止被 0 拉低 Loss)
        #     valid_parts_count = visible_parts.sum().clamp(min=1.0)
        #     proxy_distill_loss = valid_loss.sum() / valid_parts_count
        #
        #     # 加上你原有的权重因子
        #     proxy_distill_loss = proxy_distill_loss * 2.0
        foreground_embeddings = self.foreground_after_pooling_dim_reduce(foreground_embeddings)  # [N, D]

        background_embeddings = self.background_after_pooling_dim_reduce(background_embeddings)  # [N, D]
        # parts_embeddings = self.parts_after_pooling_dim_reduce(parts_embeddings)  # [N, M, D]



        # # 🌟 [工程级全场景整改] 开始执行自适应遮挡变分特征补全流水线
        # vae_recon_loss = torch.tensor(0.0, device=parts_embeddings.device)
        # distill_recon_loss = torch.tensor(0.0, device=parts_embeddings.device)
        # 🌟 [工程级全场景整改] 开始执行自适应遮挡变分特征补全流水线
        # 统一初始化所有辅助分支输出变量，彻底杜绝消融关闭模块时的 UnboundLocalError
        zero_scalar = torch.tensor(0.0, device=parts_embeddings.device, dtype=parts_embeddings.dtype)
        vae_recon_loss = zero_scalar
        vae_kl_loss = zero_scalar
        sia_loss = zero_scalar
        distill_recon_loss = zero_scalar
        _vae_feat = parts_embeddings
        vae_confidence = torch.ones_like(parts_visibility.float())

        # ========== 🌟 控制变量核心 1：永远截留一份“真实原始特征” ==========
        parts_embeddings_raw = parts_embeddings
        global_features_cond = global_embeddings.detach()
        N, K, D = parts_embeddings_raw.size()

        # ==========================================================
        # 🚀 救命级修复：把 soft_vis 的计算提前到这里！
        # 因为测试期的检索 (Retrieval) 马上就要用到它，必须在检索前算好！
        # ==========================================================
        if self.training and external_parts_masks is not None:
            part_maps = external_parts_masks.argmax(dim=1)
            soft_vis = torch.zeros(N, self.parts_num, device=x.device)
            for p in range(self.parts_num):
                soft_vis[:, p] = (part_maps == (p + 1)).any(dim=-1).any(dim=-1).float()
        else:
            soft_vis = parts_visibility.float()
        vis_mask_expanded = soft_vis.unsqueeze(-1)

        # ==========================================================
        # 🛠️ 终极全局双开关 (供你进行严格的消融实验对比)
        # ==========================================================
        # 开关1: 是否纯净解耦？(True: 补偿特征不参与前向，彻底保护基线；False: 你的原版串联逻辑)
        USE_PURE_AUXILIARY = getattr(self, 'USE_PURE_AUXILIARY', False)

        # 开关2: 是否统一靶点？(True: 强迫 VAE 重构记忆库的完美答案；False: VAE 瞎猜)
        # 注意: 此开关仅在开启了 Memory (use_memory_prompt=True) 时才有意义
        UNIFY_VAE_TARGET = getattr(self, 'UNIFY_VAE_TARGET', False)
        # from IPython import embed;embed();quit()
        # ==========================================================
        # 模块 1：独立的记忆检索 (Retrieval) —— 两种模式共用
        # ==========================================================
        memory_features_cond = None
        retrieved_part_features = None
        if self.use_memory_prompt and memory_bank is not None:
            if self.training and pids is not None:
                memory_features_cond = memory_bank[pids].detach()
                if part_memory_bank is not None:
                    retrieved_part_features = part_memory_bank[pids].detach()
            else:
                with torch.no_grad():
                    g_norm = nn.functional.normalize(global_features_cond, dim=-1)
                    m_norm = nn.functional.normalize(memory_bank, dim=-1)
                    sim_matrix = g_norm @ m_norm.T
                    top1_idx = sim_matrix.argmax(dim=1)

                    memory_features_cond = memory_bank[top1_idx].detach()
                    if part_memory_bank is not None:
                        retrieved_part_features = part_memory_bank[top1_idx].detach()
                with torch.no_grad():
                    if self.use_memory_prompt and memory_bank is not None:
                        # =========================================================
                        # 🌟 1. 全局特征检索 (提供基础的“大局观”锚点，防止盲人摸象)
                        # =========================================================
                        g_norm = nn.functional.normalize(global_features_cond, dim=-1)
                        m_norm = nn.functional.normalize(memory_bank, dim=-1)
                        sim_global = g_norm @ m_norm.T  # [N, M]

                        # 如果没有局部记忆库，直接退化为全局检索
                        if part_memory_bank is None:
                            top1_idx = sim_global.argmax(dim=1)
                            memory_features_cond = memory_bank[top1_idx].detach()
                            retrieved_part_features = None
                        else:
                            # =========================================================
                            # 🌟 2. 连续可见度感知的局部检索 (Soft Local Matching)
                            # =========================================================
                            N, K, D = parts_embeddings_raw.shape
                            M = part_memory_bank.shape[0]
                            memory_bank_3d = part_memory_bank.view(M, K, D)

                            # 🚨 破解陷阱 1：废弃 >0.5 的硬阈值！直接使用连续概率作为权重
                            vis_weight = soft_vis.unsqueeze(1)  # [N, 1, K]

                            # 特征 L2 归一化
                            q_parts_norm = nn.functional.normalize(parts_embeddings_raw, p=2, dim=-1)  # [N, K, D]
                            m_parts_norm = nn.functional.normalize(memory_bank_3d, p=2, dim=-1)  # [M, K, D]

                            # 计算细粒度的部位相似度矩阵 [N, M, K]
                            part_sims = torch.einsum('nkd,mkd->nmk', q_parts_norm, m_parts_norm)

                            # 🚨 破解陷阱 2：使用加权求和，而不是除以有效个数！
                            # 遮挡越少的图片，局部特征能提供的总相似度越高，这符合物理直觉
                            # 除以 K (部位总数) 将其归一化到 0~1 之间，防止数值膨胀
                            sim_local = (part_sims * vis_weight).sum(dim=2) / K  # [N, M]

                            # =========================================================
                            # 🌟 3. 终极融合：全局-局部联合决策 (Hyperparameter Tuning!)
                            # =========================================================
                            # 🚨 这里是你必须要调的超参数：LOCAL_WEIGHT
                            # 0.0 = 纯全局检索 (基线)
                            # 0.5 = 全局局部各占一半 (推荐起点)
                            # 1.0 = 纯局部检索 (极易引入白衬衫歧义)
                            LOCAL_WEIGHT = getattr(self.model_cfg, 'local_retrieval_weight', 0.5)
                            # from IPython import embed;embed();quit()
                            sim_matrix = (1.0 - LOCAL_WEIGHT) * sim_global + LOCAL_WEIGHT * sim_local

                            # 得到融合后的最强 Top-1 索引
                            top1_idx = sim_matrix.argmax(dim=1)
                            retrieved_part_features = memory_bank_3d[top1_idx].detach()

                    # =========================================================
                    # 4. 图匹配与不确定性门控融合
                    # =========================================================
                    if getattr(self, 'if_parts_cross_compensator', False) and \
                            getattr(self, 'use_memory_prompt', False) and \
                            retrieved_part_features is not None:

                        # 拿到正确的局部特征后，送入图匹配补偿器
                        _, matched_features = self.crossgraph_compensator(
                            parts_embeddings_raw,
                            soft_vis,
                            retrieved_part_features,
                            text_features=prompt_embs[:, 1:].detach()
                        )

                        # 动态不确定性门控 (保护机制)
                        cat_feat = torch.cat([parts_embeddings_raw, matched_features], dim=-1)
                        learned_gate = self.uncertainty_estimator(cat_feat)

                        # 提取刚刚算出的最高相似度，作为启发式惩罚项
                        max_sim_score = sim_matrix[torch.arange(N), top1_idx].view(N, 1, 1)
                        heuristic_gate = torch.clamp((max_sim_score - 0.4) / 0.3, min=0.0, max=1.0)

                        final_gate = learned_gate * heuristic_gate
                        parts_embeddings = matched_features * final_gate + parts_embeddings_raw * (1.0 - final_gate)

                    else:
                        parts_embeddings = parts_embeddings_raw


        # # 准备掩码
        # if self.training and external_parts_masks is not None:
        #     part_maps = external_parts_masks.argmax(dim=1)
        #     vis_mask = torch.zeros(N, self.parts_num, device=x.device)
        #     for p in range(self.parts_num):
        #         vis_mask[:, p] = (part_maps == (p + 1)).any(dim=-1).any(dim=-1).float()
        # else:
        #     vis_mask = (parts_visibility > 0.5).float()
        # vis_mask_expanded = vis_mask.unsqueeze(-1)
        # ==========================================================
        # 🚀 取消硬阈值，采用 ProFD 原生的连续可见度概率 (Soft Visibility)
        # # ==========================================================
        # if self.training and external_parts_masks is not None:
        #     # 如果使用外部硬标签（解析图），转为 float 保持接口一致
        #     part_maps = external_parts_masks.argmax(dim=1)
        #     soft_vis = torch.zeros(N, self.parts_num, device=x.device)
        #     for p in range(self.parts_num):
        #         soft_vis[:, p] = (part_maps == (p + 1)).any(dim=-1).any(dim=-1).float()
        # else:
        #     # 🌟 直接使用 ProFD 原生的跨注意力概率值！不需要 > 0.5
        #     soft_vis = parts_visibility.float()  # 形状 [N, K]，值在 0~1 之间
        # vis_mask_expanded = soft_vis.unsqueeze(-1)

        # ==========================================================
        # 🚀 核心架构分流控制
        # ==========================================================
        if USE_PURE_AUXILIARY:
            # ----------------------------------------------------------
            # 【新架构】纯净解耦模式 (Pure Auxiliary)
            # ----------------------------------------------------------
            # 1. 绝对锁定前向特征！
            parts_embeddings = parts_embeddings_raw

            # 2. VAE (MaskedFeatureCompensator) 仅作 Loss 旁支
            if self.if_parts_symmetric_vae:
                vae_teacher = None
                # 判断是否开启【统一靶点】
                if UNIFY_VAE_TARGET and self.use_memory_prompt and retrieved_part_features is not None:
                    vae_teacher = retrieved_part_features.view(N, K, D).detach()

                # _vae_feat, kl_sym_loss, vae_recon_loss = self.vae_compensator(
                #     parts_embeddings_raw,
                #     vis_mask,
                #     global_features_cond,
                #     memory_features_cond,
                #     teacher_target=vae_teacher  # 🌟 传入靶点
                # )
                # _vae_feat, kl_sym_loss, vae_recon_loss = self.vae_compensator(
                #     parts_embeddings_raw,
                #     soft_vis,  # 🌟 传入软概率
                #     global_features_cond,
                #     memory_features_cond,
                #     teacher_target=vae_teacher,
                #     text_prompts=prompt_embs[:, 1:].detach()  # 🌟 核心：注入文本先验！
                # )
                # _vae_feat, kl_sym_loss, vae_recon_loss = self.vae_compensator(
                #     parts_embeddings_raw,
                #     soft_vis,
                #     global_features_cond,
                #     memory_features_cond,
                #     teacher_target=vae_teacher,
                #     text_prompts=prompt_embs[:, 1:].detach(),
                #     pids=pids  # <---- 🌟 加上这极其重要的一行！
                # )
                print("parts_embeddings_raw:", parts_embeddings_raw.shape)
                print("prompt_embs:", prompt_embs.shape)
                print("prompt_embs[:, 1:]:", prompt_embs[:, 1:].shape)
                print("soft_vis:", soft_vis.shape)
                from IPython import embed;embed();quit()
                # (
                #     _vae_feat,
                #     vae_kl_loss,
                #     vae_recon_loss,
                #     sia_loss
                # ) = self.vae_compensator(
                #     parts_embeddings_raw,
                #     soft_vis,
                #     global_features_cond=global_features_cond,
                #     memory_features_cond=memory_features_cond,
                #     teacher_target=vae_teacher,
                #     text_prompts=prompt_embs[:, 1:].detach(),
                #     pids=pids
                # )
                (
                    _vae_feat,
                    vae_kl_loss,
                    vae_recon_loss,
                    sia_loss,
                    vae_confidence  # <--- 接收置信度
                ) = self.vae_compensator(
                    parts_embeddings_raw,
                    soft_vis,
                    global_features_cond=global_features_cond,
                    memory_features_cond=memory_features_cond,
                    teacher_target=vae_teacher,
                    # text_prompts=prompt_embs[:, 1:].detach(),
                    text_prompts=prompt_embs[:, 1:].detach() if self.use_vae_text_prior else None,
                    pids=pids
                )
            else:
                # 兜底逻辑：如果没开 VAE，置信度全为 1.0
                vae_confidence = torch.ones_like(soft_vis)
            # 3. 图匹配 (CrossGraph) 仅作 Teacher 提取
            target_for_distill = None
            if self.if_parts_cross_compensator:
                if self.use_memory_prompt and retrieved_part_features is not None:
                    memory_nodes = retrieved_part_features.view(N, K, D)
                else:
                    memory_nodes = parts_embeddings_raw

                _, matched_features = self.crossgraph_compensator(
                    parts_embeddings_raw,
                    soft_vis,
                    memory_nodes,
                    text_features=prompt_embs[:, 1:].detach()
                )
                target_for_distill = matched_features.detach()

            else:
                # 🌟 [原样保留你的兜底逻辑] 没开图匹配，直接拿记忆当 Teacher
                if self.use_memory_prompt and retrieved_part_features is not None:
                    target_for_distill = retrieved_part_features.view(N, K, D).detach()

        else:
            # ----------------------------------------------------------
            # 【旧架构】前向特征覆盖模式 (你的原版代码，原封不动)
            # ----------------------------------------------------------
            if self.if_parts_symmetric_vae:
                vae_teacher = None
                if UNIFY_VAE_TARGET and self.use_memory_prompt and retrieved_part_features is not None:
                    vae_teacher = retrieved_part_features.view(N, K, D).detach()

                # parts_embeddings, kl_sym_loss, vae_recon_loss = self.vae_compensator(
                #     parts_embeddings_raw,
                #     vis_mask,
                #     global_features_cond,
                #     memory_features_cond,
                #     teacher_target=vae_teacher
                # )
                # _, kl_sym_loss, vae_recon_loss = self.vae_compensator(
                #     parts_embeddings_raw,
                #     vis_mask,
                #     global_features_cond,
                #     memory_features_cond,
                #     teacher_target=vae_teacher
                # )
                # _vae_feat, kl_sym_loss, vae_recon_loss = self.vae_compensator(
                #     parts_embeddings_raw,
                #     soft_vis,  # 🌟 传入软概率
                #     global_features_cond,
                #     memory_features_cond,
                #     teacher_target=vae_teacher,
                #     text_prompts=prompt_embs[:, 1:].detach()  # 🌟 核心：注入文本先验！
                # )
                # _vae_feat, kl_sym_loss, vae_recon_loss = self.vae_compensator(
                #     parts_embeddings_raw,
                #     soft_vis,
                #     global_features_cond,
                #     memory_features_cond,
                #     teacher_target=vae_teacher,
                #     text_prompts=prompt_embs[:, 1:].detach(),
                #     pids=pids  # <---- 🌟 加上这极其重要的一行！
                # )
                # print("parts_embeddings_raw:", parts_embeddings_raw.shape)
                # print("prompt_embs:", prompt_embs.shape)
                # print("prompt_embs[:, 1:]:", prompt_embs[:, 1:].shape)
                # print("soft_vis:", soft_vis.shape)
                # from IPython import embed;
                # embed();
                # quit()
                # (
                #     _vae_feat,
                #     vae_kl_loss,
                #     vae_recon_loss,
                #     sia_loss
                # ) = self.vae_compensator(
                #     parts_embeddings_raw,
                #     soft_vis,
                #     global_features_cond=global_features_cond,
                #     memory_features_cond=memory_features_cond,
                #     teacher_target=vae_teacher,
                #     text_prompts=prompt_embs[:, 1:].detach(),
                #     pids=pids
                # )

                (
                    _vae_feat,
                    vae_kl_loss,
                    vae_recon_loss,
                    sia_loss,
                    vae_confidence  # <--- 接收置信度
                ) = self.vae_compensator(
                    parts_embeddings_raw,
                    soft_vis,
                    global_features_cond=global_features_cond,
                    memory_features_cond=memory_features_cond,
                    teacher_target=vae_teacher,
                    text_prompts=prompt_embs[:, 1:].detach(),
                    pids=pids
                )
            else:
                # 兜底逻辑：如果没开 VAE，置信度全为 1.0
                vae_confidence = torch.ones_like(soft_vis)
            target_for_distill = None
            if self.if_parts_cross_compensator:
                if self.use_memory_prompt and retrieved_part_features is not None:
                    memory_nodes = retrieved_part_features.view(N, K, D)
                else:
                    memory_nodes = parts_embeddings_raw

                # # 图匹配覆盖前向特征
                # parts_embeddings, matched_features = self.crossgraph_compensator(
                #     parts_embeddings,
                #     soft_vis,
                #     memory_nodes,
                #     text_features=prompt_embs[:, 1:].detach()
                # )
                _, matched_features = self.crossgraph_compensator(
                    parts_embeddings,
                    soft_vis,
                    memory_nodes,
                    text_features=prompt_embs[:, 1:].detach()
                )
                target_for_distill = matched_features.detach()

            else:
                # 🌟 兜底逻辑
                if self.use_memory_prompt and retrieved_part_features is not None:
                    target_for_distill = retrieved_part_features.view(N, K, D).detach()

            # # 🌟 [原样保留] 测试期安全锁
            # if not self.training:
            #     parts_embeddings = parts_embeddings_raw

        # ==========================================================
        # 模块 4：反向监督发力 —— 拓扑感知蒸馏 (Backward Distillation)
        # (原版逻辑，完全不变)
        # ==========================================================
        if self.use_memory_prompt and target_for_distill is not None:
            if self.training:
                # occluded_mask = (vis_mask_expanded == 0).squeeze(-1) #bug 错误
                occluded_mask = (soft_vis < 0.5)

                if occluded_mask.any():
                    # pred_feat = parts_embeddings_raw[occluded_mask]
                    pred_feat = parts_embeddings[occluded_mask]
                    target_feat = target_for_distill[occluded_mask]

                    pred_feat = nn.functional.normalize(pred_feat, p=2, dim=-1)
                    target_feat = nn.functional.normalize(target_feat, p=2, dim=-1)
                    cos_sim = nn.functional.cosine_similarity(pred_feat, target_feat, dim=-1)

                    lambda_distill = 1.0
                    distill_recon_loss = ((1.0 - cos_sim).mean()) * lambda_distill

        # Concatenated part features
        concat_parts_embeddings = parts_embeddings.flatten(1, 2)  # [N, K*D]

        # Identity classification scores
        bn_global_embeddings, global_cls_score = self.global_identity_classifier(
            global_embeddings)  # [N, D], [N, num_classes]
        bn_background_embeddings, background_cls_score = self.background_identity_classifier(
            background_embeddings)  # [N, D], [N, num_classes]
        bn_foreground_embeddings, foreground_cls_score = self.foreground_identity_classifier(
            foreground_embeddings)  # [N, D], [N, num_classes]
        bn_concat_parts_embeddings, concat_parts_cls_score = self.concat_parts_identity_classifier(
            concat_parts_embeddings)  # [N, K*D], [N, num_classes]
        bn_parts_embeddings, parts_cls_score = self.parts_identity_classification(self.dim_reduce_output, N,
                                                                                  parts_embeddings)  # [N, K, D], [N, K, num_classes]

        # Parts visibility
        # parts_visibility_dai = torch.sigmoid(
        #     torch.cat([item(parts_embeddings_raw[:, i]) for i, item in enumerate(self.IAI)], dim=1))
        parts_visibility_dai = torch.sigmoid(
            torch.cat([item(parts_embeddings[:, i]) for i, item in enumerate(self.IAI)], dim=1))
        # parts_visibility_DAI = parts_visibility_dai+torch.sigmoid(self.DAI(parts_embeddings)).squeeze()
        # # 原代码：
        # parts_visibility_DAI = parts_visibility_dai
        # parts_visibility_DAI = torch.softmax(parts_visibility_DAI / 0.1, dim=1)
        # # 替换为以下代码：
        # # ==========================================
        # # 动态融合 VAE 置信度 (UDR: Uncertainty-guided Dynamic Retrieval)
        # # ==========================================
        # if not self.training and self.if_parts_symmetric_vae:
        #     # 测试期：DAI 判断特征是否“好认”，VAE 判断结构是否“确信”
        #     # 乘性融合：只有既“好认”又“确信”的部位，才能在检索中获得高权重
        #     fused_visibility = parts_visibility_dai * vae_confidence
        #
        #     # 使用原生 0.1 的温度系数进行锐化，拉开好坏特征的差距
        #     parts_visibility_DAI = torch.softmax(fused_visibility / 0.1, dim=1)
        # else:
        #     # 训练期：保持原生计算流不动，保证正常反向传播
        #     parts_visibility_DAI = torch.softmax(parts_visibility_dai / 0.1, dim=1)
        # if not self.training and self.enable_diff_feat:
        #  你的严谨逻辑：只有当 VAE 开启，且重建和 KL 散度在训练期都真实生效时，才应用置信度融合
        is_vae_valid = (
                self.if_parts_symmetric_vae and
                self.vae_recon_weight > 0.0 and
                self.vae_kl_weight > 0.0
        )
        # Always explain why PMFC inference is active/inactive when diagnostics are requested.
        log_pmfc_ablation = os.environ.get("PMFC_ABLATION_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}
        if (not self.training) and log_pmfc_ablation and not getattr(self, "_pmfc_gate_status_logged", False):
            print(
                "[PMFC_GATE_CHECK] "
                f"training={self.training}; "
                f"if_parts_symmetric_vae={self.if_parts_symmetric_vae}; "
                f"vae_recon_weight={self.vae_recon_weight}; "
                f"vae_kl_weight={self.vae_kl_weight}; "
                f"is_vae_valid={is_vae_valid}; "
                f"PMFC_REPLACE_FEATURE={os.environ.get('PMFC_REPLACE_FEATURE', '1')}"
            )
            self._pmfc_gate_status_logged = True

        # ==========================================================
        # 1. 检索权重计算（DAI vs. IAI），与特征替换完全解耦
        # ==========================================================
        if not self.training and is_vae_valid:
            fused_scores = parts_visibility_dai * vae_confidence
            parts_visibility_DAI = torch.softmax(fused_scores / 0.1, dim=1)
        else:
            parts_visibility_DAI = torch.softmax(parts_visibility_dai / 0.1, dim=1)

        # ==========================================================
        # 2. 特征替换 / 软融合（单一优先级链，杜绝互相覆盖）
        # ==========================================================
        parts_embeddings = parts_embeddings_raw
        gate_loss = torch.zeros((), device=parts_embeddings_raw.device, dtype=parts_embeddings_raw.dtype)

        # 解析环境变量覆盖（仅推理期用于消融脚本临时接管）
        env_mode = os.environ.get("PMFC_REPLACE_MODE")
        if os.environ.get("PMFC_REPLACE_FEATURE", "1") == "0":
            env_mode = "off"

        # 决定当前前向走哪条分支
        use_learned_gate = (
                self.use_adaptive_soft_gate
                and is_vae_valid
                and (getattr(self, "gate_active", True) if self.training else (env_mode is None))
        )

        if use_learned_gate:
            # --- 分支 A：可学习软门控（训练期主路径 & 推理期默认路径） ---
            s = parts_visibility_dai.detach()  # [N, K]
            mu = s.mean(dim=1, keepdim=True)
            sigma = s.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-6)
            z_score = (s - mu) / sigma

            temp = self.gate_temp.clamp(min=0.05, max=1.0)
            rel_gate = torch.sigmoid((self.gate_tau_rel.clamp(-2.0, 0.5) - z_score) / temp)
            abs_gate = torch.sigmoid((self.gate_abs_ceil - s) / 0.1)
            conf_gate = vae_confidence.detach().clamp(0.0, 1.0)

            raw_alpha = (rel_gate * abs_gate * conf_gate).clamp(1e-6, 1.0 - 1e-6)
            alpha = raw_alpha * self.gate_max_alpha  # [N, K]

            raw_feat = parts_embeddings_raw
            if self.training and self.raw_branch_drop_prob > 0.0:
                drop_mask = (torch.rand_like(alpha) < self.raw_branch_drop_prob).unsqueeze(-1)
                raw_feat = raw_feat.masked_fill(drop_mask, 0.0)

            parts_embeddings = (1.0 - alpha.unsqueeze(-1)) * raw_feat + alpha.unsqueeze(-1) * _vae_feat

            if self.training and external_parts_masks is not None:
                gt_vis = (external_parts_masks[:, 1:].amax(dim=(2, 3)) > 0.5).float()
                # gate_loss = F.binary_cross_entropy(raw_alpha.float(), (1.0 - gt_vis).float())
                with torch.cuda.amp.autocast(enabled=False):
                    gate_loss = F.binary_cross_entropy(raw_alpha.float(), (1.0 - gt_vis).float())

        elif not self.training and is_vae_valid:
            # --- 分支 B：推理期规则阈值控制（未开软门控，或被环境变量显式接管） ---
            replace_mode = (env_mode if env_mode is not None else getattr(self, "pmfc_replace_mode", "off"))
            replace_mode = str(replace_mode).strip().lower()

            if replace_mode in ("off", "none", "false", "0", ""):
                parts_embeddings = parts_embeddings_raw

            elif replace_mode == "static":
                thresh = float(os.environ.get("PMFC_REPLACE_THRESH", "0.1"))
                replace_mask = (parts_visibility_dai < thresh).unsqueeze(-1)
                parts_embeddings = torch.where(replace_mask, _vae_feat, parts_embeddings_raw)

            elif replace_mode in ("adaptive_hard", "adaptive_soft"):
                s = parts_visibility_dai  # [N, K]
                c_vae = vae_confidence  # [N, K]

                gamma = float(os.environ.get("PMFC_ADAPT_GAMMA", "1.0"))
                tau_abs = float(os.environ.get("PMFC_ADAPT_ABS_MAX", "0.55"))
                tau_floor = float(os.environ.get("PMFC_ADAPT_FLOOR", "0.15"))
                tau_conf = float(os.environ.get("PMFC_VAE_CONF_MIN", "0.50"))

                mu = s.mean(dim=1, keepdim=True)
                sigma = s.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-6)

                iai_low = (s < tau_floor) | ((s < (mu - gamma * sigma)) & (s < tau_abs))
                valid_mask = iai_low & (c_vae > tau_conf)  # [N, K]

                if replace_mode == "adaptive_hard":
                    parts_embeddings = torch.where(valid_mask.unsqueeze(-1), _vae_feat, parts_embeddings_raw)
                else:
                    alpha = (valid_mask.float() * c_vae).clamp(0.0, 1.0).unsqueeze(-1)
                    parts_embeddings = (1.0 - alpha) * parts_embeddings_raw + alpha * _vae_feat

            else:
                raise ValueError(f"Unknown pmfc_replace_mode: {replace_mode}")



        # ================= DAI Runtime Debug =================
        # 通过环境变量 DEBUG_DAI_EMBED=1 开启，只进入一次
        if (
                not self.training
                and os.environ.get("DEBUG_DAI_EMBED", "0") == "1"
                and not getattr(self, "_dai_debug_embed_done", False)
        ):
            self._dai_debug_embed_done = True

            # 原始 IAI sigmoid 分数
            s = parts_visibility_dai.detach().float()

            # VAE 后验方差导出的置信度
            c = vae_confidence.detach().float()

            # 模型实际输出的 DAI 权重
            actual_dai = parts_visibility_DAI.detach().float()

            # 对照一：不融合 VAE 置信度
            iai_only = torch.softmax(s / 0.1, dim=1)

            # 对照二：严格按照当前 DAI 公式计算
            expected_dai = torch.softmax(
                (s * c) / 0.1, dim=1
            )

            def report(name, x):
                x = x.float()
                print(
                    f"{name}: shape={tuple(x.shape)}, "
                    f"min={x.min().item():.8f}, "
                    f"mean={x.mean().item():.8f}, "
                    f"max={x.max().item():.8f}, "
                    f"std={x.std(unbiased=False).item():.8f}"
                )

            print("\n========== DAI RUNTIME DEBUG ==========")
            print("self.training:", self.training)
            print("if_parts_symmetric_vae:", self.if_parts_symmetric_vae)
            print("vae_recon_weight:", self.vae_recon_weight)
            print("vae_kl_weight:", self.vae_kl_weight)
            print("is_vae_valid:", is_vae_valid)

            report("IAI sigmoid scores", s)
            report("VAE confidence", c)
            report("Actual model DAI weights", actual_dai)
            report("IAI-only weights", iai_only)
            report("Formula-reconstructed DAI weights", expected_dai)

            print(
                "Confidence std per image, mean:",
                c.std(dim=1, unbiased=False).mean().item()
            )
            print(
                "Mean abs(actual DAI - IAI-only):",
                (actual_dai - iai_only).abs().mean().item()
            )
            print(
                "Max abs(actual DAI - IAI-only):",
                (actual_dai - iai_only).abs().max().item()
            )
            print(
                "Mean abs(actual DAI - expected DAI):",
                (actual_dai - expected_dai).abs().mean().item()
            )
            print(
                "Max abs(actual DAI - expected DAI):",
                (actual_dai - expected_dai).abs().max().item()
            )

            print("\n--- First image: values for each part ---")
            print("IAI scores: ", s[0].cpu().tolist())
            print("VAE conf:   ", c[0].cpu().tolist())
            print("IAI weights:", iai_only[0].cpu().tolist())
            print("Actual DAI: ", actual_dai[0].cpu().tolist())
            print("Expected DAI:", expected_dai[0].cpu().tolist())

            print("========== ENTER INTERACTIVE DEBUG ==========\n")

            from IPython import embed
            embed()
        # =====================================================
        # IMPORTANT: test config selects BN_PARTS. Recompute it from the final
        # post-replacement (or raw, in the ablation) feature tensor. In the
        # original code snapshot BN_PARTS was computed before the replacement.
        if not self.training and is_vae_valid:
            # Keep the BN_PARTS computed before PMFC replacement for diagnostics.
            # Then explicitly recompute BN_PARTS from the final selected parts.
            bn_parts_before_pmfc = bn_parts_embeddings
            bn_parts_embeddings, parts_cls_score = self.parts_identity_classification(
                self.dim_reduce_output, N, parts_embeddings
            )

            log_pmfc_ablation = os.environ.get("PMFC_ABLATION_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}
            if log_pmfc_ablation:
                # pmfc_replace_enabled = os.environ.get("PMFC_REPLACE_FEATURE", "1").strip().lower() not in {"0", "false","off", "no"}
                diag_replace_on = os.environ.get("PMFC_DIAG_REPLACE_ON", "1").strip().lower() not in {"0", "false",
                                                                                                      "off", "no"}

                # Each row below is one batch. `triggered` means IAI < 0.1;
                # it does NOT alone prove that the final feature numerically changed.
                trigger = replace_mask.squeeze(-1).bool()  # [N, K]
                _mask = locals().get("replace_mask", None)
                trigger = _mask.squeeze(-1).bool() if _mask is not None else torch.zeros_like(
                    parts_visibility_dai, dtype=torch.bool)




                total_pairs = int(trigger.numel())
                triggered = int(trigger.sum().detach().item())

                candidate_delta = torch.norm(_vae_feat - parts_embeddings_raw, dim=-1)
                final_delta = torch.norm(parts_embeddings - parts_embeddings_raw, dim=-1)
                candidate_changed = trigger & (candidate_delta > 1e-8)
                actually_changed = trigger & (final_delta > 1e-8)
                all_final_changed = final_delta > 1e-8
                cos_raw_vae = F.cosine_similarity(parts_embeddings_raw, _vae_feat, dim=-1, eps=1e-8)

                # Show the actual IAI score distribution so a zero trigger count
                # can be distinguished from a broken gate. Candidate thresholds
                # below are diagnostic only; they do not change the 0.1 rule.
                iai_flat = parts_visibility_dai.detach().float().reshape(-1)
                iai_sorted, _ = torch.sort(iai_flat)
                def _pct(sorted_vals, pct):
                    if sorted_vals.numel() == 0:
                        return float("nan")
                    idx = int(round((sorted_vals.numel() - 1) * pct / 100.0))
                    return float(sorted_vals[idx].item())
                iai_min = _pct(iai_sorted, 0)
                iai_p01 = _pct(iai_sorted, 1)
                iai_p05 = _pct(iai_sorted, 5)
                iai_p10 = _pct(iai_sorted, 10)
                iai_p50 = _pct(iai_sorted, 50)
                iai_p90 = _pct(iai_sorted, 90)
                iai_p95 = _pct(iai_sorted, 95)
                iai_p99 = _pct(iai_sorted, 99)
                iai_max = _pct(iai_sorted, 100)
                diagnostic_thresholds = (0.1, 0.2, 0.3, 0.5)
                threshold_counts = {
                    threshold: int((iai_flat < threshold).sum().item())
                    for threshold in diagnostic_thresholds
                }
                candidate_delta_all_mean = float(candidate_delta.detach().float().mean().item())
                candidate_cos_all_mean = float(cos_raw_vae.detach().float().mean().item())

                bn_delta = torch.norm(bn_parts_embeddings - bn_parts_before_pmfc, dim=-1)
                bn_changed = bn_delta > 1e-8

                def _masked_mean(value, mask):
                    if bool(mask.any().item()):
                        return float(value[mask].detach().float().mean().item())
                    return float("nan")

                candidate_delta_trigger_mean = _masked_mean(candidate_delta, trigger)
                final_delta_trigger_mean = _masked_mean(final_delta, trigger)
                cosine_trigger_mean = _masked_mean(cos_raw_vae, trigger)
                bn_delta_mean = float(bn_delta.detach().float().mean().item())

                stats = getattr(self, "_pmfc_effective_diag_stats", None)
                if stats is None:
                    stats = {
                        "batches": 0, "part_samples": 0, "triggered": 0,
                        "candidate_changed_at_trigger": 0, "actually_changed_at_trigger": 0,
                        "final_changed_all": 0, "bn_changed": 0,
                        "sum_candidate_delta_trigger": 0.0, "n_candidate_delta_trigger": 0,
                        "sum_final_delta_trigger": 0.0, "n_final_delta_trigger": 0,
                        "sum_cos_trigger": 0.0, "n_cos_trigger": 0,
                        "sum_bn_delta_mean": 0.0,
                        "count_lt_0p1": 0, "count_lt_0p2": 0,
                        "count_lt_0p3": 0, "count_lt_0p5": 0,
                        "sum_candidate_delta_all": 0.0, "sum_candidate_cos_all": 0.0,
                        "n_candidate_all": 0,
                    }
                    self._pmfc_effective_diag_stats = stats
                stats["batches"] += 1
                stats["part_samples"] += total_pairs
                stats["triggered"] += triggered
                stats["candidate_changed_at_trigger"] += int(candidate_changed.sum().detach().item())
                stats["actually_changed_at_trigger"] += int(actually_changed.sum().detach().item()) if diag_replace_on else 0
                stats["final_changed_all"] += int(all_final_changed.sum().detach().item())
                stats["bn_changed"] += int(bn_changed.sum().detach().item())
                if triggered:
                    stats["sum_candidate_delta_trigger"] += float(candidate_delta[trigger].detach().float().sum().item())
                    stats["n_candidate_delta_trigger"] += triggered
                    stats["sum_final_delta_trigger"] += float(final_delta[trigger].detach().float().sum().item())
                    stats["n_final_delta_trigger"] += triggered
                    stats["sum_cos_trigger"] += float(cos_raw_vae[trigger].detach().float().sum().item())
                    stats["n_cos_trigger"] += triggered
                stats["sum_bn_delta_mean"] += bn_delta_mean
                stats["count_lt_0p1"] += threshold_counts[0.1]
                stats["count_lt_0p2"] += threshold_counts[0.2]
                stats["count_lt_0p3"] += threshold_counts[0.3]
                stats["count_lt_0p5"] += threshold_counts[0.5]
                stats["sum_candidate_delta_all"] += candidate_delta_all_mean * total_pairs
                stats["sum_candidate_cos_all"] += candidate_cos_all_mean * total_pairs
                stats["n_candidate_all"] += total_pairs

                mode = "ON" if diag_replace_on else "OFF"
                print(
                    f"[PMFC_EFFECTIVE][batch={stats['batches']}] mode={mode}; "
                    f"gate=ACTIVE; trigger_rule=(IAI<0.1); triggered={triggered}/{total_pairs} "
                    f"({100.0 * triggered / max(total_pairs, 1):.2f}%); "
                    f"candidate_diff_at_trigger={int(candidate_changed.sum().item())}/{triggered}; "
                    f"final_part_changed_at_trigger={int(actually_changed.sum().item())}/{triggered}; "
                    f"final_part_changed_all={int(all_final_changed.sum().item())}/{total_pairs}; "
                    f"mean_norm(raw-vae)@trigger={candidate_delta_trigger_mean:.6g}; "
                    f"mean_norm(final-raw)@trigger={final_delta_trigger_mean:.6g}; "
                    f"mean_cos(raw,vae)@trigger={cosine_trigger_mean:.6g}; "
                    f"candidate_norm_delta_all_mean={candidate_delta_all_mean:.6g}; "
                    f"candidate_cos_raw_vae_all_mean={candidate_cos_all_mean:.6g}; "
                    f"IAI[min,p01,p05,p10,p50,p90,p95,p99,max]="
                    f"[{iai_min:.4f},{iai_p01:.4f},{iai_p05:.4f},{iai_p10:.4f},{iai_p50:.4f},{iai_p90:.4f},{iai_p95:.4f},{iai_p99:.4f},{iai_max:.4f}]; "
                    f"candidate_trigger_counts(<0.1,<0.2,<0.3,<0.5)="
                    f"[{threshold_counts[0.1]},{threshold_counts[0.2]},{threshold_counts[0.3]},{threshold_counts[0.5]}]; "
                    f"BN_PARTS_changed={int(bn_changed.sum().item())}/{int(bn_changed.numel())}; "
                    f"BN_PARTS_mean_delta_norm={bn_delta_mean:.6g}"
                )
                if diag_replace_on and triggered == 0:
                    print("[PMFC_EXPECTATION] No IAI score in this batch was < 0.1; PMFC replacement did NOT occur in this batch.")
                elif diag_replace_on and triggered > 0 and int(actually_changed.sum().item()) == 0:
                    print("[PMFC_WARNING] Threshold triggered, but final part tensors did not numerically change at triggered positions; inspect candidate feature deltas and tensor route.")
                elif (not diag_replace_on) and triggered > 0:
                    print("[PMFC_EXPECTATION] Threshold would trigger, but replacement is OFF; final part features should remain unchanged.")

                trig_pct = 100.0 * stats["triggered"] / max(stats["part_samples"], 1)
                real_pct = 100.0 * stats["actually_changed_at_trigger"] / max(stats["part_samples"], 1)
                mean_cand = stats["sum_candidate_delta_trigger"] / max(stats["n_candidate_delta_trigger"], 1)
                mean_final = stats["sum_final_delta_trigger"] / max(stats["n_final_delta_trigger"], 1)
                mean_cos = stats["sum_cos_trigger"] / max(stats["n_cos_trigger"], 1)
                mean_bn = stats["sum_bn_delta_mean"] / max(stats["batches"], 1)
                print(
                    f"[PMFC_EFFECTIVE_CUM] mode={mode}; batches={stats['batches']}; "
                    f"triggered={stats['triggered']}/{stats['part_samples']} ({trig_pct:.2f}%); "
                    f"candidate_diff_at_trigger={stats['candidate_changed_at_trigger']}/{stats['triggered']}; "
                    f"actually_changed_at_trigger={stats['actually_changed_at_trigger']}/{stats['triggered']}; "
                    f"mean_norm(raw-vae)@trigger={mean_cand:.6g}; "
                    f"mean_norm(final-raw)@trigger={mean_final:.6g}; "
                    f"mean_cos(raw,vae)@trigger={mean_cos:.6g}; "
                    f"candidate_norm_delta_all_mean={stats['sum_candidate_delta_all'] / max(stats['n_candidate_all'], 1):.6g}; "
                    f"candidate_cos_raw_vae_all_mean={stats['sum_candidate_cos_all'] / max(stats['n_candidate_all'], 1):.6g}; "
                    f"candidate_trigger_counts_cumulative(<0.1,<0.2,<0.3,<0.5)="
                    f"[{stats['count_lt_0p1']},{stats['count_lt_0p2']},{stats['count_lt_0p3']},{stats['count_lt_0p5']}]; "
                    f"BN_PARTS_changed_total={stats['bn_changed']}; "
                    f"mean_batch_BN_PARTS_delta_norm={mean_bn:.6g}"
                )

        # ==========================================
        # Outputs
        # embeddings = {
        #         #     GLOBAL: global_embeddings,  # [N, D]
        #         #     BACKGROUND: background_embeddings,  # [N, D]
        #         #     FOREGROUND: foreground_embeddings,  # [N, D]
        #         #     CONCAT_PARTS: concat_parts_embeddings,  # [N, K*D]
        #         #     PARTS: parts_embeddings,  # [N, K, D]
        #         #     BN_GLOBAL: bn_global_embeddings,  # [N, D]
        #         #     BN_BACKGROUND: bn_background_embeddings,  # [N, D]
        #         #     BN_FOREGROUND: bn_foreground_embeddings,  # [N, D]
        #         #     BN_CONCAT_PARTS: bn_concat_parts_embeddings,  # [N, K*D]
        #         #     BN_PARTS: bn_parts_embeddings,  #  [N, K, D]
        #         #     # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
        #         #     # 'ex_parts': concat_parts_embeddings,
        #         #     # 'ex_global': global_embeddings,
        #         #     EX_PARTS: concat_parts_embeddings,
        #         #     # 🌟 [工程补丁] 将对称流形相似性 Loss 整合挂载进输出字典，保护原有接口无损
        #         #     'vae_recon_loss': vae_recon_loss,
        #         #     'distill_recon_loss': distill_recon_loss,
        #         #     # 🌟 把我们刚刚算的代理蒸馏 Loss 放进字典
        #         #     'proxy_distill_loss': proxy_distill_loss
        #         # }
        embeddings = {
            GLOBAL: global_embeddings,  # [N, D]
            BACKGROUND: background_embeddings,  # [N, D]
            FOREGROUND: foreground_embeddings,  # [N, D]
            CONCAT_PARTS: concat_parts_embeddings,  # [N, K*D]
            PARTS: parts_embeddings,  # [N, K, D]
            BN_GLOBAL: bn_global_embeddings,  # [N, D]
            BN_BACKGROUND: bn_background_embeddings,  # [N, D]
            BN_FOREGROUND: bn_foreground_embeddings,  # [N, D]
            BN_CONCAT_PARTS: bn_concat_parts_embeddings,  # [N, K*D]
            BN_PARTS: bn_parts_embeddings,  # [N, K, D]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # 'ex_parts': concat_parts_embeddings,
            # 'ex_global': global_embeddings,
            EX_PARTS: concat_parts_embeddings,
            # 🌟 [工程补丁] 将对称流形相似性 Loss 整合挂载进输出字典，保护原有接口无损
            'vae_recon_loss': vae_recon_loss,
            'vae_kl_loss': vae_kl_loss,
            'sia_loss': sia_loss,
            # 🌟 把我们刚刚算的代理蒸馏 Loss 放进字典
            'proxy_distill_loss': proxy_distill_loss
        }
        embeddings['gate_loss'] = gate_loss
        visibility_scores = {
            GLOBAL: global_visibility,  # [N]
            BACKGROUND: background_visibility,  # [N]
            FOREGROUND: foreground_visibility,  # [N]
            CONCAT_PARTS: concat_parts_visibility,  # [N]
            PARTS: parts_visibility,  # [N, K]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # # 'ex_parts': parts_visibility,
            # 'ex_parts': torch.cat([background_visibility.unsqueeze(1), parts_visibility], dim=1),
            # 'ex_global': global_visibility,
            # # 🌟 [关键补丁] 满足 part_based_engine 548行的测试硬编码需求
            # 'dai': parts_visibility,
            EX_PARTS: torch.cat([background_visibility.unsqueeze(1), parts_visibility], dim=1),
            DAI: parts_visibility_DAI,
        }

        id_cls_scores = {
            GLOBAL: global_cls_score,  # [N, num_classes]
            BACKGROUND: background_cls_score,  # [N, num_classes]
            FOREGROUND: foreground_cls_score,  # [N, num_classes]
            CONCAT_PARTS: concat_parts_cls_score,  # [N, num_classes]
            PARTS: parts_cls_score,  # [N, K, num_classes]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # 'ex_parts': parts_cls_score,
            # 'ex_global': global_cls_score,
        }

        masks = {
            GLOBAL: global_masks,  # [N, Hf, Wf]
            BACKGROUND: background_masks,  # [N, Hf, Wf]
            FOREGROUND: foreground_masks,  # [N, Hf, Wf]
            CONCAT_PARTS: foreground_masks,  # [N, Hf, Wf]
            PARTS: parts_masks,  # [N, K, Hf, Wf]
            # # 🌟 新增下面这两行“补丁”，骗过 ClusterMemoryAMP 引擎：
            # 'ex_parts': parts_masks,
            # 'ex_global': global_masks,
        }
        # ==============================================================
        # 🌟 终极核心修复：专为 Occ-Duke 的 bpa_loss 构造 10 通道列表
        # 绝对不碰上面的任何逻辑，保证 Market1501 依然完美运行！
        # ==============================================================
        # 从 9 通道的概率图里分离出背景和部位
        bg_prob = pixels_parts_probabilities[:, 0:1]  # [N, 1, H, W]
        parts_prob = pixels_parts_probabilities[:, 1:]  # [N, 8, H, W]

        # 物理合成前景概率 (前景 = 1 - 背景)
        fg_prob = 1.0 - bg_prob

        # 强行拼装成引擎索要的 10 通道 (顺序: 背景, 前景, 8部位)
        attn_scores_10 = torch.cat([bg_prob, fg_prob, parts_prob], dim=1)
        # 防止除零和极值导致 loss 出现 NaN
        attn_scores_10 = attn_scores_10 / (attn_scores_10.sum(dim=1, keepdim=True) + 1e-8)
        # if self.upsample == False:
        #     return embeddings, visibility_scores, id_cls_scores, pixels_cls_scores, spatial_features, masks
        # else:
        #     return embeddings, visibility_scores, id_cls_scores, upsample_pixels_cls_scores, spatial_features, masks
        # 🚨 以 [attn_scores_10, cls_scores] 的 列表 形式返回！
        if self.upsample == False:
            return embeddings, visibility_scores, id_cls_scores, [attn_scores_10,
                                                                  pixels_cls_scores], spatial_features, masks
        else:
            return embeddings, visibility_scores, id_cls_scores, [attn_scores_10,
                                                                  upsample_pixels_cls_scores], spatial_features, masks
    def parts_identity_classification(self, D, N, parts_embeddings):
        if self.shared_parts_id_classifier:
            # apply the same classifier on each part embedding, classifier weights are therefore shared across parts
            parts_embeddings = parts_embeddings.flatten(0, 1)  # [N*K, D]
            bn_part_embeddings, part_cls_score = self.parts_identity_classifier(parts_embeddings)
            bn_part_embeddings = bn_part_embeddings.view([N, self.parts_num, D])
            part_cls_score = part_cls_score.view([N, self.parts_num, -1])
        else:
            # apply K classifiers on each of the K part embedding, each part has therefore it's own classifier weights
            scores = []
            embeddings = []
            for i, parts_identity_classifier in enumerate(self.parts_identity_classifier):
                bn_part_embeddings, part_cls_score = parts_identity_classifier(parts_embeddings[:, i])
                scores.append(part_cls_score.unsqueeze(1))
                embeddings.append(bn_part_embeddings.unsqueeze(1))
            part_cls_score = torch.cat(scores, 1)
            bn_part_embeddings = torch.cat(embeddings, 1)

        return bn_part_embeddings, part_cls_score

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))


def clipreid(num_classes, loss='part_based', pretrained=True, config=None, **kwargs):
    model = build_transformer(num_classes,camera_num=kwargs['camera_num'], cfg=config)
    return model

from .clip import clip


def load_clip_to_cpu(cfg, backbone_name, h_resolution, w_resolution, vision_stride_size, num_classes):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)
    return model


class PromptLearner(nn.Module):
    def __init__(self, num_class, dtype, token_embedding):
        super().__init__()
        # if dataset_name == "VehicleID" or dataset_name == "veri":
        #     ctx_init = "A photo of a X X X X vehicle."
        # else:
        #     ctx_init = "A photo of a X X X X person."
        ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx:, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label=None):
        if label == None:
            prefix = self.token_prefix[:, :2, :]
            suffix = self.token_suffix
            stuff = self.token_suffix[:, -1, :].expand(4 + 3, -1).unsqueeze(0)
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    suffix,  # (n_cls, *, dim)
                    stuff,
                ],
                dim=1,
            )
        else:
            cls_ctx = self.cls_ctx[label]
            b = label.shape[0]
            prefix = self.token_prefix.expand(b, -1, -1)
            suffix = self.token_suffix.expand(b, -1, -1)

            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    cls_ctx,  # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        return prompts


class Agg_PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a vehicle."
        else:
            ctx_init = "A photo of a person."

        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.embedding = embedding

    def forward(self):
        return self.embedding


class ConditionalPromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        # cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        # nn.init.normal_(cls_vectors, std=0.02)
        # self.cls_ctx = nn.Parameter(cls_vectors)
        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(768, 768 // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(768 // 16, ctx_dim * n_cls_ctx))
        ]))
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx:, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, img):
        cls_ctx = self.meta_net[img].reshape(img.shape[0], -1, 512)
        b = img.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)

        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                cls_ctx,  # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )

        return prompts

class PromptLearnerPose(nn.Module):
    def __init__(self, cfg, clip_model):
        super().__init__()
        if cfg.model.bpbreid.masks.preprocess == 'eight':
            posenames = ['background', 'head', 'left_arm', 'right_arm', 'torso', 'left_leg', 'right_leg', 'left_feet', 'right_feet']
        elif cfg.model.bpbreid.masks.preprocess == 'five_v':
            posenames = ['background', 'head', 'upper_arms_torso', 'lower_arms_torso', 'legs', 'feet']
        n_cls = len(posenames)
        n_ctx = cfg.TRAINER.COOP.N_CTX
        ctx_init = cfg.TRAINER.COOP.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        # clip_imsize = clip_model.visual.input_resolution
        # cfg_imsize = cfg.INPUT.SIZE[0]
        # assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:
            # random initialization
            if cfg.TRAINER.COOP.CSC:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        posenames = [name.replace("_", " ") for name in posenames]
        name_lens = [len(_tokenizer.encode(name)) for name in posenames]
        prompts = [prompt_prefix + " " + name + "." for name in posenames]

        tokenized_prompts = torch.cat([clip.tokenize(p).cuda() for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.COOP.CLASS_TOKEN_POSITION

        # 🚨 [新增] 一个极其轻量的 Meta-Net，用于将 DiT 特征映射为 Prompt 的微调偏移量
        self.meta_net = nn.Sequential(
            nn.Linear(512, 512 // 16),
            nn.ReLU(inplace=True),
            nn.Linear(512 // 16, self.n_ctx * ctx_dim)
        )
        # 初始化为0，确保一开始输出的偏移量为0，完美等价于原基线
        nn.init.constant_(self.meta_net[-1].weight, 0)
        nn.init.constant_(self.meta_net[-1].bias, 0)

    def forward(self, dit_global_feat=None):
        ctx = self.ctx  # [n_cls, n_ctx, 512]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        # 动态偏移逻辑：如果传入了 DiT 特征，生成偏移量
        if dit_global_feat is not None:
            B = dit_global_feat.shape[0]
            # 计算 Shift [N, n_ctx, 512]
            shift = self.meta_net(dit_global_feat).view(B, self.n_ctx, 512)
            # 对每一个类别的 ctx 都加上这个图片专属的偏移
            # ctx: [n_cls, n_ctx, 512], shift: [B, n_ctx, 512] -> [B, n_cls, n_ctx, 512]
            ctx = ctx.unsqueeze(0) + shift.unsqueeze(1)
        else:
            ctx = ctx.unsqueeze(0)  # [1, n_cls, n_ctx, 512]

        prefix = self.token_prefix.unsqueeze(0)  # [1, n_cls, 1, 512]
        suffix = self.token_suffix.unsqueeze(0)  # [1, n_cls, *, 512]

        # 拼接返回 [B, n_cls, L, 512]
        prompts = torch.cat([prefix.expand(ctx.shape[0], -1, -1, -1), ctx, suffix.expand(ctx.shape[0], -1, -1, -1)],
                            dim=2)
        return prompts

class AfterPoolingDimReduceLayer(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_p=None):
        super(AfterPoolingDimReduceLayer, self).__init__()
        # dim reduction used in ResNet and PCB
        layers = []
        layers.append(
            nn.Linear(
                input_dim, output_dim, bias=True
            )
        )
        layers.append(nn.BatchNorm1d(output_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout_p is not None:
            layers.append(nn.dropout(p=dropout_p))

        self.layers = nn.Sequential(*layers)
        self._init_params()

    def forward(self, x):
        if len(x.size()) == 3:
            N, K, _ = x.size()  # [N, K, input_dim]
            x = x.flatten(0, 1)
            x = self.layers(x)
            x = x.view(N, K, -1)
        else:
            x = self.layers(x)
        return x

    def _init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


import torch
import torch.nn as nn
from timm.models.layers import DropPath  # 确保你导入了 DropPath，这是防过拟合神器

# #为了实现你的构想，我们不能只写一个简单的 Attention，而是要打造一套“深度级联融合网络（Cascaded Fusion Network）”。我将为你提供完整的“满血版”代码，它完美集成了你要求的迭代层数控制 ($N$)、交替融合（A）、随机深度（B）和晚期融合（C）四个接口。
# class BiFusionBlock(nn.Module):
#     """
#     带头间通信和特征双向更新的单层协同融合块
#     """
#
#     def __init__(self, embed_dim=512, num_heads=8, dropout=0.1, drop_path=0.):
#         super().__init__()
#         self.vit_query_dit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#         self.dit_query_vit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#
#         self.norm_vit = nn.LayerNorm(embed_dim)
#         self.norm_dit = nn.LayerNorm(embed_dim)
#
#         self.head_communication = nn.Sequential(
#             nn.Linear(embed_dim * 2, embed_dim // 2),
#             nn.LayerNorm(embed_dim // 2),
#             nn.GELU(),
#             nn.Linear(embed_dim // 2, embed_dim * 2),
#             nn.Sigmoid()
#         )
#
#         self.out_proj = nn.Sequential(
#             nn.Linear(embed_dim * 2, embed_dim),
#             nn.LayerNorm(embed_dim)
#         )
#
#         # 🚨 独立双门控：允许 ViT 和 DiT 以不同的比例吸收融合信息
#         self.gamma_vit = nn.Parameter(torch.zeros(1))
#         self.gamma_dit = nn.Parameter(torch.zeros(1))
#
#         # 策略 B 的核心：随机深度 (Stochastic Depth)，随机跳过当前块的特征注入
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#
#     def forward(self, vit_feat, dit_feat, skip_comm=False):
#         # 策略 A/C 的核心接口：如果收到不通信指令，直接返回原特征 (恒等映射)
#         if skip_comm:
#             return vit_feat, dit_feat
#
#         norm_v = self.norm_vit(vit_feat)
#         norm_d = self.norm_dit(dit_feat)
#
#         vit_enhanced, _ = self.vit_query_dit(query=norm_v, key=norm_d, value=norm_d)
#         dit_enhanced, _ = self.dit_query_vit(query=norm_d, key=norm_v, value=norm_v)
#
#         concat_feats = torch.cat([vit_enhanced, dit_enhanced], dim=-1)
#         gate_weights = self.head_communication(concat_feats)
#         weight_vit, weight_dit = gate_weights.chunk(2, dim=-1)
#
#         routed_vit = weight_vit * vit_enhanced
#         routed_dit = weight_dit * dit_enhanced
#
#         fused_info = self.out_proj(torch.cat([routed_vit, routed_dit], dim=-1))
#
#         # 特征双向进化：ViT 和 DiT 都被更新了，带入下一层迭代！
#         final_vit = vit_feat + self.drop_path(self.gamma_vit * fused_info)
#         final_dit = dit_feat + self.drop_path(self.gamma_dit * fused_info)
#
#         return final_vit, final_dit
#
#
# class CascadedBiFusionNetwork(nn.Module):
#     """
#     深度级联协同网络 (包含防 Oversmoothing 的 3 种 SOTA 策略接口)
#     """
#
#     def __init__(self,
#                  num_layers=3,  # 迭代层数 N
#                  embed_dim=512,
#                  num_heads=8,
#                  strategy_a_alt=False,  # 策略 A: 稀疏交替融合 (隔层通信)
#                  strategy_b_drop=0.1,  # 策略 B: DropPath 概率 (0.0~1.0)
#                  strategy_c_late=0  # 策略 C: 晚期融合 (前 X 层绝对不通信，只走恒等映射)
#                  ):
#         super().__init__()
#         self.num_layers = num_layers
#         self.strategy_a_alt = strategy_a_alt
#         self.strategy_c_late = strategy_c_late
#
#         # 构建 N 个 Block，并按深度递增计算 DropPath 概率 (标准做法)
#         dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]
#
#         self.blocks = nn.ModuleList([
#             BiFusionBlock(embed_dim, num_heads, drop_path=dpr[i])
#             for i in range(num_layers)
#         ])
#
#     def forward(self, vit_feat, dit_feat):
#         curr_vit, curr_dit = vit_feat, dit_feat
#
#         for i, block in enumerate(self.blocks):
#             skip_comm = False
#
#             # 检查策略 C: 晚期融合
#             if i < self.strategy_c_late:
#                 skip_comm = True
#
#             # 检查策略 A: 稀疏交替融合 (比如只在偶数层通信: 0, 2, 4...)
#             elif self.strategy_a_alt and (i % 2 != 0):
#                 skip_comm = True
#
#             # 迭代更新双模态特征
#             curr_vit, curr_dit = block(curr_vit, curr_dit, skip_comm=skip_comm)
#
#         # 最终只需要返回提纯完毕的 ViT 主力特征用于计算 Loss
#         # 也可以返回 curr_dit 用于计算辅助蒸馏 Loss
#         return curr_vit

# class BiFusionBlock(nn.Module):
#     """
#     带独立前馈网络和分组处理机制的双向协同融合块
#     """
#
#     def __init__(self, embed_dim=512, num_heads=8, dropout=0.1, drop_path=0.):
#         super().__init__()
#
#         # ==========================================
#         # 1. 跨模态交叉注意力 (通道打通 - Inter-modal)
#         # ==========================================
#         self.vit_cross_dit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#         self.dit_cross_vit = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#
#         # ==========================================
#         # 2. 模态内自注意力 (分组不打通 - Intra-modal) -> 专供 skip_comm 使用！
#         # ==========================================
#         self.vit_self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#         self.dit_self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
#
#         # 归一化层
#         self.norm1_v = nn.LayerNorm(embed_dim)
#         self.norm1_d = nn.LayerNorm(embed_dim)
#         self.norm2_v = nn.LayerNorm(embed_dim)
#         self.norm2_d = nn.LayerNorm(embed_dim)
#
#         # ==========================================
#         # 3. 独立的前馈网络 FFN (保证非线性深度提取)
#         # ==========================================
#         self.ffn_v = nn.Sequential(
#             nn.Linear(embed_dim, embed_dim * 4),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(embed_dim * 4, embed_dim),
#             nn.Dropout(dropout)
#         )
#         self.ffn_d = nn.Sequential(
#             nn.Linear(embed_dim, embed_dim * 4),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(embed_dim * 4, embed_dim),
#             nn.Dropout(dropout)
#         )
#
#         # 🚨 四重独立零初始化门控，杜绝任何特征串味
#         self.gamma_v1 = nn.Parameter(torch.zeros(1))
#         self.gamma_d1 = nn.Parameter(torch.zeros(1))
#         self.gamma_v2 = nn.Parameter(torch.zeros(1))
#         self.gamma_d2 = nn.Parameter(torch.zeros(1))
#
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#
#     def forward(self, vit_feat, dit_feat, skip_comm=False):
#         norm_v = self.norm1_v(vit_feat)
#         norm_d = self.norm1_d(dit_feat)
#
#         # --------------------------------------------------
#         # 步骤 1：注意力信息提取 (打通 or 分组)
#         # --------------------------------------------------
#         if not skip_comm:
#             # 正常通信：ViT 去查 DiT，DiT 去查 ViT (跨模态吸收)
#             attn_v, _ = self.vit_cross_dit(query=norm_v, key=norm_d, value=norm_d)
#             attn_d, _ = self.dit_cross_vit(query=norm_d, key=norm_v, value=norm_v)
#         else:
#             # 🚨 真正的跳过通信：类似 ShuffleNet 的分组卷积！
#             # 互不打通，但利用自注意力继续提取深层特征，维持网络深度
#             attn_v, _ = self.vit_self_attn(query=norm_v, key=norm_v, value=norm_v)
#             attn_d, _ = self.dit_self_attn(query=norm_d, key=norm_d, value=norm_d)
#
#         # 残差更新 1：各自加上自己提取到的特征
#         vit_feat = vit_feat + self.drop_path(self.gamma_v1 * attn_v)
#         dit_feat = dit_feat + self.drop_path(self.gamma_d1 * attn_d)
#
#         # --------------------------------------------------
#         # 步骤 2：独立 FFN 深层强化 (每个分支各自处理)
#         # --------------------------------------------------
#         vit_feat = vit_feat + self.drop_path(self.gamma_v2 * self.ffn_v(self.norm2_v(vit_feat)))
#         dit_feat = dit_feat + self.drop_path(self.gamma_d2 * self.ffn_d(self.norm2_d(dit_feat)))
#
#         return vit_feat, dit_feat
#
#
# class CascadedBiFusionNetwork(nn.Module):
#     """
#     深度级联协同网络 (满血重构版)
#     """
#
#     def __init__(self,
#                  num_layers=3,
#                  embed_dim=512,
#                  num_heads=8,
#                  strategy_a_alt=False,
#                  strategy_b_drop=0.1,
#                  strategy_c_late=0
#                  ):
#         super().__init__()
#         self.num_layers = num_layers
#         self.strategy_a_alt = strategy_a_alt
#         self.strategy_c_late = strategy_c_late
#
#         # 按深度递增计算 DropPath 概率，防止深层网络过拟合
#         dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]
#
#         self.blocks = nn.ModuleList([
#             BiFusionBlock(embed_dim, num_heads, drop_path=dpr[i])
#             for i in range(num_layers)
#         ])
#
#     def forward(self, vit_feat, dit_feat):
#         curr_vit, curr_dit = vit_feat, dit_feat
#
#         for i, block in enumerate(self.blocks):
#             skip_comm = False
#
#             # 策略 C: 晚期融合 (前期独立提取特征)
#             if i < self.strategy_c_late:
#                 skip_comm = True
#
#             # 策略 A: 稀疏交替融合 (偶数层独立，奇数层打通，缓解 Oversmoothing)
#             elif self.strategy_a_alt and (i % 2 != 0):
#                 skip_comm = True
#
#             # 执行当前 Block
#             curr_vit, curr_dit = block(curr_vit, curr_dit, skip_comm=skip_comm)
#
#         return curr_vit


import torch
import torch.nn as nn
from timm.models.layers import DropPath
import torch.utils.checkpoint as checkpoint
# ====================================================
# 🚀 救命神技：工厂函数 (Factory Function)
# 放在类外面，彻底隔绝 Python for 循环的闭包陷阱！
# ====================================================
def create_checkpoint_fn(block_instance, h_val, w_val, skip_val):
    def custom_forward(v, d):
        return block_instance(v, d, H=h_val, W=w_val, skip_comm=skip_val)
    return custom_forward

class InvertedModalityShuffleBlock(nn.Module):
    """
    倒置模态洗牌融合块 (2D 空间混合完全体)
    """

    def __init__(self, embed_dim=512, expand_ratio=2, drop_path=0.):
        super().__init__()
        hidden_dim = int(embed_dim * expand_ratio)

        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_d = nn.LayerNorm(embed_dim)

        # 1. 升维 (Inverted Expansion)
        self.expand_v = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.expand_d = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.act_expand = nn.GELU()

        # ====================================================
        # 🌟 完美修复：使用真正的 2D Depthwise Conv
        # 还原真实的物理拓扑，彻底消灭 1D 卷积的“幽灵边缘”
        # ====================================================
        self.dwconv_v = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)
        self.dwconv_d = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False)

        self.norm_dw_v = nn.LayerNorm(hidden_dim)
        self.norm_dw_d = nn.LayerNorm(hidden_dim)
        self.act_dw = nn.GELU()

        # 3. 线性瓶颈降维 (Linear Bottleneck)
        self.project_v = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.project_d = nn.Linear(hidden_dim, embed_dim, bias=False)

        # 4. 自适应通道门控 (SE Gate)
        self.se_v = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid()
        )
        self.se_d = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim, bias=False),
            nn.Sigmoid()
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        # # ====================================================
        # # 🚀 救命修复：残差分支零初始化 (Zero Initialization)
        # # 确保在初始状态下，新模块对 ViT 和 DiT 原特征的干扰严格为 0！
        # # ====================================================
        # nn.init.constant_(self.project_v.weight, 0)
        # nn.init.constant_(self.project_d.weight, 0)
        #
        # # 顺手把升维层的权重稍微调小一点，防止一开始梯度爆炸
        # nn.init.normal_(self.expand_v.weight, std=0.02)
        # nn.init.normal_(self.expand_d.weight, std=0.02)

    # 🌟 新增传入参数：H (高度) 和 W (宽度)
    def forward(self, vit_feat, dit_feat, H, W, skip_comm=False):
        B, L, D = vit_feat.shape
        # 安全校验：确保传入的 H * W 等于序列长度
        assert L == H * W, f"Sequence length {L} does not match H({H}) * W({W})"

        v_h = self.norm_v(vit_feat)
        d_h = self.norm_d(dit_feat)

        # 1. 升维 -> [B, L, hidden_dim]
        v_h = self.act_expand(self.expand_v(v_h))
        d_h = self.act_expand(self.expand_d(d_h))

        # 🔥 通道洗牌 (Cross-Modal Channel Shuffle)
        if not skip_comm:
            v_h1, v_h2 = v_h.chunk(2, dim=-1)
            d_h1, d_h2 = d_h.chunk(2, dim=-1)
            v_mixed = torch.cat([v_h1, d_h2], dim=-1)
            d_mixed = torch.cat([d_h1, v_h2], dim=-1)
        else:
            v_mixed, d_mixed = v_h, d_h

        # ====================================================
        # 🌟 完美修复：2D 空间混合 (Reshape -> Conv2d -> Flatten)
        # ====================================================
        # [B, L, C] -> permute -> [B, C, L] -> reshape -> [B, C, H, W]
        v_mixed_2d = v_mixed.permute(0, 2, 1).reshape(B, -1, H, W)
        v_mixed_2d = self.dwconv_v(v_mixed_2d)
        # [B, C, H, W] -> flatten -> [B, C, L] -> permute -> [B, L, C]
        v_mixed = v_mixed_2d.flatten(2).permute(0, 2, 1)
        v_mixed = self.act_dw(self.norm_dw_v(v_mixed))

        # DiT 分支同理操作
        d_mixed_2d = d_mixed.permute(0, 2, 1).reshape(B, -1, H, W)
        d_mixed_2d = self.dwconv_d(d_mixed_2d)
        d_mixed = d_mixed_2d.flatten(2).permute(0, 2, 1)
        d_mixed = self.act_dw(self.norm_dw_d(d_mixed))

        # 3. 线性瓶颈降维 -> [B, L, D]
        v_out = self.project_v(v_mixed)
        d_out = self.project_d(d_mixed)

        # 4. 自适应门控
        se_weight_v = self.se_v(v_out.mean(dim=1, keepdim=True))
        se_weight_d = self.se_d(d_out.mean(dim=1, keepdim=True))

        v_out = v_out * se_weight_v
        d_out = d_out * se_weight_d

        # 5. 残差连接 + DropPath
        final_vit = vit_feat + self.drop_path(v_out)
        final_dit = dit_feat + self.drop_path(d_out)

        return final_vit, final_dit


class CascadedBiFusionNetwork(nn.Module):
    """
    深度级联协同网络 (兼容 2D 空间混合)
    """

    def __init__(self, num_layers=3, embed_dim=512, strategy_a_alt=False, strategy_b_drop=0.1, strategy_c_late=0,expand_ratio=2):
        super().__init__()
        self.num_layers = num_layers
        self.strategy_a_alt = strategy_a_alt
        self.strategy_c_late = strategy_c_late

        dpr = [x.item() for x in torch.linspace(0, strategy_b_drop, num_layers)]

        # 挂载最新的 InvertedModalityShuffleBlock
        self.blocks = nn.ModuleList([
            InvertedModalityShuffleBlock(embed_dim=embed_dim,expand_ratio=expand_ratio, drop_path=dpr[i])
            for i in range(num_layers)
        ])

    # # 🌟 顶层网络也要接收 H 和 W
    # def forward(self, vit_feat, dit_feat, H, W):
    #     curr_vit, curr_dit = vit_feat, dit_feat
    #
    #     for i, block in enumerate(self.blocks):
    #         skip_comm = False
    #         if i < self.strategy_c_late:
    #             skip_comm = True
    #         elif self.strategy_a_alt and (i % 2 != 0):
    #             skip_comm = True
    #         curr_vit, curr_dit = block(curr_vit, curr_dit, H=H, W=W, skip_comm=skip_comm)
    #
    #     return curr_vit
    def forward(self, vit_feat, dit_feat, H, W):
        curr_vit, curr_dit = vit_feat, dit_feat

        for i, block in enumerate(self.blocks):
            skip_comm = False
            if i < self.strategy_c_late:
                skip_comm = True
            elif self.strategy_a_alt and (i % 2 != 0):
                skip_comm = True

            # 🚀 开启无损显存压缩
            if self.training and curr_vit.requires_grad:
                # 1. 动态生成纯净的前向函数
                ckpt_fn = create_checkpoint_fn(block, H, W, skip_comm)
                # 2. 使用最原生的 checkpoint，不再依赖容易报错的 use_reentrant 参数
                curr_vit, curr_dit = checkpoint.checkpoint(ckpt_fn, curr_vit, curr_dit)
            else:
                curr_vit, curr_dit = block(curr_vit, curr_dit, H=H, W=W, skip_comm=skip_comm)

        return curr_vit


# class SymmetricVariationalCompensator(nn.Module):
#     """
#     SOTA 工程级变分自编码与对称先验补偿模块
#     支持 8 节点与 5 节点配置自适应切换，具备确定性推理与概率性训练特性
#     """
#
#     def __init__(self, embed_dim=512, parts_num=8, preprocess_type='eight'):
#         super().__init__()
#         self.parts_num = parts_num
#         self.embed_dim = embed_dim
#         self.preprocess_type = preprocess_type
#
#         # # 变分编码器：映射到隐空间均值与对数方差
#         # self.encoder_mu = nn.Sequential(
#         #     nn.Linear(embed_dim, embed_dim),
#         #     nn.BatchNorm1d(embed_dim),
#         #     nn.ReLU(),
#         #     nn.Linear(embed_dim, embed_dim)
#         # )
#         # self.encoder_logvar = nn.Sequential(
#         #     nn.Linear(embed_dim, embed_dim),
#         #     nn.BatchNorm1d(embed_dim),
#         #     nn.ReLU(),
#         #     nn.Linear(embed_dim, embed_dim)
#         # )
#         # 原本输入是 embed_dim，现在改为 embed_dim * 2，因为我们要把 Global Feature 拼进来作为“同类”指引！
#         self.encoder_mu = nn.Sequential(
#             nn.Linear(embed_dim * 2, embed_dim),  # 🌟 这里变 * 2
#             nn.BatchNorm1d(embed_dim),
#             nn.ReLU(),
#             nn.Linear(embed_dim, embed_dim)
#         )
#         self.encoder_logvar = nn.Sequential(
#             nn.Linear(embed_dim * 2, embed_dim),  # 🌟 这里变 * 2
#             nn.BatchNorm1d(embed_dim),
#             nn.ReLU(),
#             nn.Linear(embed_dim, embed_dim)
#         )
#
#         # 解码器：从隐空间重构并补偿特征
#         self.decoder = nn.Sequential(
#             nn.Linear(embed_dim, embed_dim),
#             nn.BatchNorm1d(embed_dim),
#             nn.ReLU(),
#             nn.Linear(embed_dim, embed_dim)
#         )
#
#         # 映射剔除背景(index 0)后的8部位(0~7)标准解剖拓扑对称对:
#         # 0:head, 1:left_arm, 2:right_arm, 3:torso, 4:left_leg, 5:right_leg, 6:left_feet, 7:right_feet
#         if self.preprocess_type == 'eight' and self.parts_num == 8:
#             self.sym_pairs = [(1, 2), (4, 5), (6, 7)]
#         else:
#             self.sym_pairs = []  # 5节点或其余配置无显式左右对称，降级运行
#
#     # def forward(self, part_features, visibility):
#     #     """
#     #     part_features: [N, K, D]
#     #     visibility: [N, K] (值为 0.0 或 1.0)
#     #     """
#     #     N, K, D = part_features.size()
#     #     flat_features = part_features.flatten(0, 1)  # [N*K, D]
#     #
#     #     # 1. 变分映射
#     #     mu = self.encoder_mu(flat_features).view(N, K, D)
#     #     logvar = self.encoder_logvar(flat_features).view(N, K, D)
#     #
#     #     # 2. 重参数化采样 (训练时激活随机扰动增强鲁棒性，测试时保持确定性均值)
#     #     if self.training:
#     #         std = torch.exp(0.5 * logvar)
#     #         eps = torch.randn_like(std)
#     #         z = mu + eps * std
#     #     else:
#     #         z = mu
#     #
#     #     # 3. 特征恢复解码
#     #     compensated_features = self.decoder(z.flatten(0, 1)).view(N, K, D)
#     #
#     #     # 4. 门控混合：可见区域锁定原始特征，全隐式恢复遮挡特征
#     #     vis_expanded = visibility.unsqueeze(-1)  # [N, K, 1]
#     #     final_features = vis_expanded * part_features + (1.0 - vis_expanded) * compensated_features
#     #
#     #     # 5. 跨对称流形分布约束
#     #     kl_loss = torch.tensor(0.0, device=part_features.device)
#     #     if self.training and len(self.sym_pairs) > 0:
#     #         kl_loss = self.compute_kl_loss(mu, logvar, visibility)
#     #
#     #     return final_features, kl_loss
#     def forward(self, part_features, visibility,global_feature):
#         # N, K, D = part_features.size()
#         #
#         # # ========== 🌟 救命级修改 1：梯度物理隔离 ==========
#         # # 强制切断梯度！让 VAE 的混乱 KL 散度绝对无法反向传播回 ProFD 骨干网络
#         # # 这样骨干网络完全按照原版的方式健康收敛，保住 Baseline！
#         # detached_features = part_features.detach()
#         # flat_features = detached_features.flatten(0, 1)  # [N*K, D]
#         #
#         # # 1. 变分映射
#         # mu = self.encoder_mu(flat_features).view(N, K, D)
#         # logvar = self.encoder_logvar(flat_features).view(N, K, D)
#         if not self.training:
#             # 推理时不瞎猜，让下游的 DAI 模块通过可见度分数自然丢弃遮挡部分
#             return part_features, torch.tensor(0.0).to(part_features.device), torch.tensor(0.0).to(part_features.device)
#         N, K, D = part_features.size()
#         detached_features = part_features.detach()
#         # ========== 🌟 你的直觉实现：将全局身份特征注入生成过程 ==========
#         # global_feature 的形状是 [N, D]
#         # 把它扩展到每个部件上: [N, K, D]
#         global_expanded = global_feature.unsqueeze(1).expand(N, K, D).detach()
#         # 把局部特征和全局身份特征拼在一起: [N, K, 2D]
#         # 这等于告诉 VAE：“请根据这个人的整体身份，去猜他被遮挡的腿长什么样！”
#         condition_input = torch.cat([detached_features, global_expanded], dim=-1)
#         flat_input = condition_input.flatten(0, 1)  # [N*K, 2D]
#         # 1. 变分映射 (吃进去的是带身份的条件特征)
#         mu = self.encoder_mu(flat_input).view(N, K, D)
#         mu = torch.clamp(mu, min=-30.0, max=30.0)
#         logvar = self.encoder_logvar(flat_input).view(N, K, D)
#
#         # 2. 限制方差防止爆炸，并采样
#         if self.training:
#             logvar = torch.clamp(logvar, min=-10.0, max=2.0)
#             std = torch.exp(0.5 * logvar)
#             eps = torch.randn_like(std)
#             z = mu + eps * std
#         else:
#             z = mu
#
#         # 3. 特征恢复解码
#         compensated_features = self.decoder(z.flatten(0, 1)).view(N, K, D)
#
#         # ========== 🌟 救命级修改 2：引入 MSE 重构损失 ==========
#         # 我们必须教 VAE 什么是“正确的特征”。
#         # 提取那些真实的、可见的部位，要求 VAE 必须能完美复原它们
#         mse_loss = torch.tensor(0.0, device=part_features.device)
#         if self.training:
#             vis_mask = visibility > 0.5  # 找到可见部位的掩码
#             if vis_mask.any():
#                 # 强迫 VAE 生成的特征逼近真实的、未遮挡的 detached 特征
#                 mse_loss = nn.functional.mse_loss(
#                     compensated_features[vis_mask],
#                     detached_features[vis_mask]
#                 )
#
#         # 4. 门控混合
#         vis_expanded = visibility.unsqueeze(-1)
#         final_features = vis_expanded * part_features + (1.0 - vis_expanded) * compensated_features
#
#         # 5. 计算对称 KL 散度
#         kl_loss = torch.tensor(0.0, device=part_features.device)
#         if self.training and len(self.sym_pairs) > 0:
#             kl_loss = self.compute_kl_loss(mu, logvar, visibility)
#
#         return final_features, kl_loss, mse_loss  # 多返回一个 MSE Loss
#
#
#     def compute_kl_loss(self, mu, logvar, visibility):
#         kl_total = 0.0
#         active_pairs = 0
#
#         for (l_idx, r_idx) in self.sym_pairs:
#             v_l = visibility[:, l_idx] > 0.5
#             v_r = visibility[:, r_idx] > 0.5
#
#             # 情况 A: 左侧肢体遮挡，右侧肢体可见 -> 约束左侧逼近右侧分布
#             l_occ = (~v_l) & v_r
#             if l_occ.any():
#                 kl_total += self.kl_divergence(
#                     mu[l_occ, l_idx], logvar[l_occ, l_idx],
#                     mu[l_occ, r_idx].detach(), logvar[l_occ, r_idx].detach()
#                 ).mean()
#                 active_pairs += 1
#
#             # 情况 B: 右侧肢体遮挡，左侧肢体可见 -> 约束右侧逼近左侧分布
#             r_occ = (~v_r) & v_l
#             if r_occ.any():
#                 kl_total += self.kl_divergence(
#                     mu[r_occ, r_idx], logvar[r_occ, r_idx],
#                     mu[r_occ, l_idx].detach(), logvar[r_occ, l_idx].detach()
#                 ).mean()
#                 active_pairs += 1
#
#             # 情况 C: 两侧均完全遮挡 -> 逼近标准高斯先验，防止隐分布崩溃坍塌
#             both_occ = (~v_l) & (~v_r)
#             if both_occ.any():
#                 prior_mu = torch.zeros_like(mu[both_occ, l_idx])
#                 prior_logvar = torch.zeros_like(logvar[both_occ, l_idx])
#                 kl_total += self.kl_divergence(mu[both_occ, l_idx], logvar[both_occ, l_idx], prior_mu,
#                                                prior_logvar).mean()
#                 kl_total += self.kl_divergence(mu[both_occ, r_idx], logvar[both_occ, r_idx], prior_mu,
#                                                prior_logvar).mean()
#                 active_pairs += 2
#
#         return kl_total / active_pairs if active_pairs > 0 else torch.tensor(0.0, device=mu.device)
#
#     # def kl_divergence(self, mu1, logvar1, mu2, logvar2):
#     #     var1 = logvar1.exp()
#     #     var2 = logvar2.exp()
#     #     return 0.5 * (logvar2 - logvar1 + (var1 + (mu1 - mu2).pow(2)) / var2 - 1).sum(dim=-1)
#
#     def kl_divergence(self, mu1, logvar1, mu2, logvar2):
#         # ========== 🌟 数值安全防线 1：限制 logvar 的极端溢出 ==========
#         # 强制截断，防止 exp() 后产生超出 Float32 极限的 INF 或 0
#         logvar1 = torch.clamp(logvar1, min=-15.0, max=15.0)
#         logvar2 = torch.clamp(logvar2, min=-15.0, max=15.0)
#
#         var1 = logvar1.exp()
#
#         # ========== 🌟 数值安全防线 2：化除为乘，彻底杜绝除以0 ==========
#         # 原逻辑: var2 = logvar2.exp() 然后除以 var2
#         # 新逻辑: inv_var2 = exp(-logvar2) 等价于 1 / var2，避开分母爆炸
#         inv_var2 = torch.exp(-logvar2)
#
#         kl = 0.5 * (logvar2 - logvar1 + (var1 + (mu1 - mu2).pow(2)) * inv_var2 - 1)
#         return kl.sum(dim=-1)


# class MaskedFeatureCompensator(nn.Module):
#     def __init__(self, embed_dim=512, num_heads=8, num_layers=2):
#         super().__init__()
#         # 这是一个专门用来做特征推断的轻量级 Transformer
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim,
#             nhead=num_heads,
#             dim_feedforward=embed_dim * 2,
#             dropout=0.1,
#             batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # 可学习的 MASK Token (当某个部位被遮挡时，用这个向量顶替它输入 Transformer)
#         self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         nn.init.normal_(self.mask_token, std=0.02)
#
#     def forward(self, part_features, visibility, global_features_cond=None):
#         N, K, D = part_features.size()
#
#         # 记住输入特征的原始精度 (AMP 下通常是 torch.float16)
#         original_dtype = part_features.dtype
#
#         # 获取 Transformer 权重的物理真实精度 (通常是 torch.float32)
#         weight_dtype = next(self.transformer.parameters()).dtype
#
#         # 1. 准备输入序列：所有张量都强制转换为 Transformer 的物理精度
#         detached_features = part_features.detach().to(weight_dtype)
#         vis_mask = visibility.unsqueeze(-1).to(weight_dtype)
#         mask_tokens = self.mask_token.to(weight_dtype).expand(N, K, D)
#
#         input_tokens = detached_features * vis_mask + mask_tokens * (1 - vis_mask)
#
#         if global_features_cond is not None:
#             global_token = global_features_cond.unsqueeze(1).detach().to(weight_dtype)
#             input_tokens = torch.cat([global_token, input_tokens], dim=1)
#
#         # ========== 🌟 终极护城河：强行关闭 AMP 自动混合精度 ==========
#         # 彻底阻断 PyTorch 底层 C++ Fast Path 的精度崩溃 Bug。
#         # 我们在这个纯净的上下文中，用 Float32 稳稳地算完。
#         with torch.cuda.amp.autocast(enabled=False):
#             output_tokens = self.transformer(input_tokens)
#
#         # 2. 出来后，立刻将结果转回原来的 AMP 精度 (Float16)
#         output_tokens = output_tokens.to(original_dtype)
#
#         # 3. 取出推断后的局部特征
#         if global_features_cond is not None:
#             compensated_features = output_tokens[:, 1:, :]
#         else:
#             compensated_features = output_tokens
#
#         # 4. 计算重构损失 (全在原始精度 original_dtype 下进行)
#         detached_features_orig = part_features.detach()
#         mse_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#         if self.training:
#             vis_bool = visibility > 0.5
#             if vis_bool.any():
#                 cos_sim = nn.functional.cosine_similarity(
#                     compensated_features[vis_bool],
#                     detached_features_orig[vis_bool],
#                     dim=-1
#                 )
#                 mse_loss = (1.0 - cos_sim).mean()
#
#         # 5. 软硬门控融合 (仅替换遮挡部位)
#         vis_mask_orig = visibility.unsqueeze(-1).to(original_dtype)
#         final_features = detached_features_orig * vis_mask_orig + compensated_features * (1 - vis_mask_orig)
#
#         # Feature MAE 无需 KL 散度
#         dummy_kl = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#         return final_features, dummy_kl, mse_loss


import torch
import torch.nn as nn


# class MaskedFeatureCompensator(nn.Module):
#     def __init__(self, embed_dim=512, num_heads=8, num_layers=2):
#         super().__init__()
#         # 专门用于特征推断的轻量级 Transformer (Feature MAE)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim,
#             nhead=num_heads,
#             dim_feedforward=embed_dim * 2,
#             dropout=0.1,
#             batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # 遮挡部位的占位符 Token
#         self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         nn.init.normal_(self.mask_token, std=0.02)
#
#         # InfoNCE 对比损失的温度系数
#         self.tau = 0.07
#
#     # def forward(self, part_features, visibility, global_features_cond=None, memory_features_cond=None):
#     #     N, K, D = part_features.size()
#     #     original_dtype = part_features.dtype
#     #     weight_dtype = next(self.transformer.parameters()).dtype
#     #
#     #     # 1. 对齐精度，拦截梯度
#     #     detached_features = part_features.detach().to(weight_dtype)
#     #     vis_mask = visibility.unsqueeze(-1).to(weight_dtype)
#     #     mask_tokens = self.mask_token.to(weight_dtype).expand(N, K, D)
#     #
#     #     # 真实可见部位保留，遮挡部位换成 MASK Token
#     #     input_tokens = detached_features * vis_mask + mask_tokens * (1 - vis_mask)
#     #
#     #     # 2. 🌟 动态拼接 Prompt Tokens
#     #     offset = 0
#     #     if memory_features_cond is not None:
#     #         # 加入 Memory Prompt (提供极其精准的全局类别记忆先验)
#     #         memory_token = memory_features_cond.unsqueeze(1).detach().to(weight_dtype)
#     #         input_tokens = torch.cat([memory_token, input_tokens], dim=1)
#     #         offset += 1
#     #
#     #     if global_features_cond is not None:
#     #         # 加入 Global Prompt (提供当前图片的即时身份特征)
#     #         global_token = global_features_cond.unsqueeze(1).detach().to(weight_dtype)
#     #         input_tokens = torch.cat([global_token, input_tokens], dim=1)
#     #         offset += 1
#     #
#     #     # 3. 强行关闭 AMP 避开 PyTorch 底层 Bug，执行 Transformer 推断
#     #     with torch.cuda.amp.autocast(enabled=False):
#     #         output_tokens = self.transformer(input_tokens)
#     #
#     #     output_tokens = output_tokens.to(original_dtype)
#     #
#     #     # 4. 剥离 Prompt Tokens，取回 K 个局部特征
#     #     compensated_features = output_tokens[:, offset:, :]
#     #
#     #     # 5. 🌟 破局点一：InfoNCE Contrastive Reconstruction Loss
#     #     detached_features_orig = part_features.detach()
#     #     recon_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#     #
#     #     if self.training:
#     #         vis_bool = visibility > 0.5
#     #         if vis_bool.any():
#     #             # 提取当前 Batch 中可见的 生成特征 和 真实特征
#     #             comp_feat = compensated_features[vis_bool]  # [M, D]
#     #             real_feat = detached_features_orig[vis_bool]  # [M, D]
#     #
#     #             # 特征 L2 归一化
#     #             comp_feat_norm = nn.functional.normalize(comp_feat, p=2, dim=-1)
#     #             real_feat_norm = nn.functional.normalize(real_feat, p=2, dim=-1)
#     #
#     #             # 计算相似度矩阵: [M, M]
#     #             logits = torch.matmul(comp_feat_norm, real_feat_norm.t()) / self.tau
#     #
#     #             # InfoNCE 标签：对角线为正样本 (要求不仅像自己，还要排斥同 Batch 其他特征)
#     #             labels = torch.arange(comp_feat_norm.size(0), device=comp_feat.device)
#     #
#     #             # 强悍的对比损失
#     #             recon_loss = nn.functional.cross_entropy(logits, labels).to(original_dtype)
#     #
#     #     # 6. 门控融合，最终输出
#     #     vis_mask_orig = visibility.unsqueeze(-1).to(original_dtype)
#     #     final_features = detached_features_orig * vis_mask_orig + compensated_features * (1 - vis_mask_orig)
#     #
#     #     dummy_kl = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#     #
#     #     # 返回 final_features, 假KL(为了外层解包兼容), 强大的对比重构损失
#     #     return final_features, dummy_kl, recon_loss
#     # 🌟 1. 在 forward 定义中新增 teacher_target=None
#     # 🌟 修改点 1：新增 teacher_target=None 参数
#     def forward(self, part_features, visibility, global_features_cond=None, memory_features_cond=None,
#                 teacher_target=None):
#         N, K, D = part_features.size()
#         original_dtype = part_features.dtype
#         weight_dtype = next(self.transformer.parameters()).dtype
#
#         # 1. 对齐精度，拦截梯度
#         detached_features = part_features.detach().to(weight_dtype)
#         vis_mask = visibility.unsqueeze(-1).to(weight_dtype)
#         mask_tokens = self.mask_token.to(weight_dtype).expand(N, K, D)
#
#         input_tokens = detached_features * vis_mask + mask_tokens * (1 - vis_mask)
#
#         # 2. 动态拼接 Prompt Tokens
#         offset = 0
#         if memory_features_cond is not None:
#             memory_token = memory_features_cond.unsqueeze(1).detach().to(weight_dtype)
#             input_tokens = torch.cat([memory_token, input_tokens], dim=1)
#             offset += 1
#
#         if global_features_cond is not None:
#             global_token = global_features_cond.unsqueeze(1).detach().to(weight_dtype)
#             input_tokens = torch.cat([global_token, input_tokens], dim=1)
#             offset += 1
#
#         # 3. 强行关闭 AMP 避开 PyTorch 底层 Bug
#         with torch.cuda.amp.autocast(enabled=False):
#             output_tokens = self.transformer(input_tokens)
#
#         output_tokens = output_tokens.to(original_dtype)
#
#         # 4. 剥离 Prompt Tokens，取回 K 个局部特征
#         compensated_features = output_tokens[:, offset:, :]
#
#         # 5. 🌟 破局点一：InfoNCE Contrastive Reconstruction Loss
#         detached_features_orig = part_features.detach()
#         recon_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#
#         if self.training:
#             vis_bool = visibility > 0.5
#             if vis_bool.any():
#                 comp_feat = compensated_features[vis_bool]  # [M, D]
#
#                 # ==========================================================
#                 # 🌟 修改点 2：统一靶点分流逻辑
#                 # ==========================================================
#                 if teacher_target is not None:
#                     # 【统一靶点开启】使用外层传进来的 Memory 完美特征作为重构靶点
#                     real_feat = teacher_target[vis_bool].detach()
#                 else:
#                     # 【原版逻辑】自己跟自己玩，重构当前的残缺特征
#                     real_feat = detached_features_orig[vis_bool]
#
#                 # 特征 L2 归一化
#                 comp_feat_norm = nn.functional.normalize(comp_feat, p=2, dim=-1)
#                 real_feat_norm = nn.functional.normalize(real_feat, p=2, dim=-1)
#
#                 # 计算相似度矩阵: [M, M]
#                 logits = torch.matmul(comp_feat_norm, real_feat_norm.t()) / self.tau
#
#                 # InfoNCE 标签
#                 labels = torch.arange(comp_feat_norm.size(0), device=comp_feat.device)
#
#                 # 强悍的对比损失
#                 recon_loss = nn.functional.cross_entropy(logits, labels).to(original_dtype)
#
#         # 6. 门控融合，最终输出
#         vis_mask_orig = visibility.unsqueeze(-1).to(original_dtype)
#         final_features = detached_features_orig * vis_mask_orig + compensated_features * (1 - vis_mask_orig)
#
#         dummy_kl = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#
#         return final_features, dummy_kl, recon_loss

# # class MaskedFeatureCompensator(nn.Module):
#     """
#     基于文本提示引导与软门控的变分特征推断模块 (Prompt-Guided Soft-VAE)
#     """
#
#     def __init__(self, embed_dim=512, latent_dim=128, num_heads=8, enc_layers=2, dec_layers=1):
#         super().__init__()
#
#         # 1. 编码器 (Encoder)
#         enc_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
#             dropout=0.1, batch_first=True
#         )
#         self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
#
#         # 2. 变分信息瓶颈 (Variational Bottleneck)
#         self.fc_mu = nn.Linear(embed_dim, latent_dim)
#         self.fc_logvar = nn.Linear(embed_dim, latent_dim)
#
#         # 3. 解码器 (Decoder)
#         self.fc_dec = nn.Linear(latent_dim, embed_dim)
#         dec_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
#             dropout=0.1, batch_first=True
#         )
#         self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_layers)
#
#         # 兜底用的随机 Mask (如果没传文本特征才用这个)
#         self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         nn.init.normal_(self.mask_token, std=0.02)
#
#         # 退火参数
#         self.register_buffer('step_counter', torch.tensor(0))
#         self.beta_max = 0.005
#         self.anneal_steps = 5000.0
#
#         # InfoNCE 对比损失的温度系数
#         self.tau = 0.07
#
#     # # 🌟 新增 text_prompts 参数，接收文本语义
#     # def forward(self, part_features, soft_visibility, global_features_cond=None, memory_features_cond=None,
#     #             teacher_target=None, text_prompts=None):
#     # 🌟 1. 在 forward 定义中新增 pids=None
#     def forward(self, part_features, soft_visibility, global_features_cond=None, memory_features_cond=None,
#                 teacher_target=None, text_prompts=None, pids=None):
#         N, K, D = part_features.size()
#         original_dtype = part_features.dtype
#         weight_dtype = next(self.encoder.parameters()).dtype
#
#         # ==========================================
#         # 🌟 创新 1: 软输入融合与文本先验注入
#         # ==========================================
#         detached_features = part_features.detach().to(weight_dtype)
#         # 不再是 0/1 掩码，而是 [0, 1] 的连续权重
#         vis_weight = soft_visibility.unsqueeze(-1).to(weight_dtype)  # [N, K, 1]
#
#         if text_prompts is not None:
#             # 💡 核心爆发点：用该部位的“文字描述”去顶替遮挡区域！
#             semantic_prior = text_prompts.to(weight_dtype)
#         else:
#             semantic_prior = self.mask_token.to(weight_dtype).expand(N, K, D)
#
#         # 视觉与文本的物理连续互补
#         input_tokens = detached_features * vis_weight + semantic_prior * (1.0 - vis_weight)
#
#         # 动态拼接全局与记忆 Prompt
#         offset = 0
#         prompt_list = []
#         if memory_features_cond is not None:
#             prompt_list.append(memory_features_cond.unsqueeze(1).detach().to(weight_dtype))
#             offset += 1
#         if global_features_cond is not None:
#             prompt_list.append(global_features_cond.unsqueeze(1).detach().to(weight_dtype))
#             offset += 1
#
#         if len(prompt_list) > 0:
#             input_tokens = torch.cat(prompt_list + [input_tokens], dim=1)
#
#         # ==========================================
#         # VAE 前向推断 (避开 AMP Bug)
#         # ==========================================
#         with torch.cuda.amp.autocast(enabled=False):
#             enc_out = self.encoder(input_tokens)
#             enc_parts = enc_out[:, offset:, :]
#
#             mu = self.fc_mu(enc_parts)
#             logvar = self.fc_logvar(enc_parts)
#             logvar = torch.clamp(logvar, min=-15.0, max=15.0)
#
#             if self.training:
#                 std = torch.exp(0.5 * logvar)
#                 eps = torch.randn_like(std)
#                 z = mu + eps * std
#             else:
#                 z = mu
#
#             dec_in = self.fc_dec(z)
#             dec_out = self.decoder(dec_in)
#
#         compensated_features = dec_out.to(original_dtype)
#
#         # ==========================================
#         # 🌟 创新 2: 可见度感知的结构化重构 Loss
#         # ==========================================
#         total_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#         dummy_kl = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#         recon_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#
#         # if self.training:
#         #     # A. KL 退火散度
#         #     kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
#         #     current_step = self.step_counter.item()
#         #     beta = self.beta_max * min(1.0, current_step / self.anneal_steps)
#         #     self.step_counter += 1
#         #
#         #     # B. 结构感知余弦对齐 Loss (完全抛弃硬判定的 infoNCE)
#         #     if teacher_target is not None:
#         #         real_feat = teacher_target.detach()
#         #         # 老师是完美的 Memory，所以不管当前可不可见，全图都要向老师学习！
#         #         loss_weight = 1.0
#         #     else:
#         #         real_feat = part_features.detach()
#         #         # 老师是自己，所以只能重构那些真实可见的部位，遮挡部分不学
#         #         loss_weight = vis_weight.squeeze(-1)  # [N, K]
#         #
#         #     comp_feat_norm = nn.functional.normalize(compensated_features, p=2, dim=-1)
#         #     real_feat_norm = nn.functional.normalize(real_feat, p=2, dim=-1)
#         #
#         #     # 纯粹的结构对齐：只计算相同部位的余弦相似度
#         #     cos_sim = (comp_feat_norm * real_feat_norm).sum(dim=-1)  # [N, K]
#         #
#         #     # 损失 = (1 - 相似度) * 可见度权重
#         #     recon_loss = ((1.0 - cos_sim) * loss_weight).mean()
#         #
#         #     total_loss = recon_loss + beta * kl_loss
#         if self.training:
#             # 🚨 找到真正需要被补偿的“遮挡部位”！(或者我们可以直接监督全部，这里为了精准补偿，我们聚焦遮挡或全量)
#             # 为了让网络学会完整的身体拓扑，当拥有 Teacher 时，我们监督【全部部位】(K个)
#             # 因为被遮挡的部位输入是 Mask，输出必须逼近 Teacher；可见部位输入是 Real，输出也必须保持稳定
#
#             if teacher_target is not None:
#                 # ==========================================================
#                 # 场景 A：拥有记忆库 Teacher
#                 # 我们直接对【全身所有部位】进行 SIA-SupCon 监督！
#                 # ==========================================================
#                 comp_feat = compensated_features.flatten(0, 1)  # [N*K, D]
#                 real_feat = teacher_target.flatten(0, 1).detach()  # [N*K, D]
#
#                 # 构造 ID 和 部位索引
#                 k_idx = torch.arange(K, device=part_features.device).unsqueeze(0).expand(N, K).flatten()
#                 if pids is not None:
#                     pid_matrix = pids.unsqueeze(1).expand(N, K).flatten()
#                 else:
#                     pid_matrix = torch.arange(N, device=part_features.device).unsqueeze(1).expand(N, K).flatten()
#
#             else:
#                 # ==========================================================
#                 # 场景 B：没有 Teacher (只能自己跟自己玩)
#                 # 此时我们只能利用【可见部位】进行自监督，防止网络崩溃
#                 # ==========================================================
#                 vis_bool = soft_visibility > 0.5
#                 if not vis_bool.any():
#                     return final_features, dummy_kl, recon_loss  # 极端情况跳过
#
#                 comp_feat = compensated_features[vis_bool]
#                 real_feat = detached_features_orig[vis_bool]
#
#                 k_idx = torch.arange(K, device=part_features.device).unsqueeze(0).expand(N, K)[vis_bool]
#                 if pids is not None:
#                     pid_matrix = pids.unsqueeze(1).expand(N, K)[vis_bool]
#                 else:
#                     pid_matrix = torch.arange(N, device=part_features.device).unsqueeze(1).expand(N, K)[vis_bool]
#
#             # --- 下面是通用的 SIA-SupCon (语义身份双重感知对比) ---
#             comp_feat_norm = nn.functional.normalize(comp_feat, p=2, dim=-1)
#             real_feat_norm = nn.functional.normalize(real_feat, p=2, dim=-1)
#
#             logits = torch.matmul(comp_feat_norm, real_feat_norm.t()) / self.tau  # [M, M]
#
#             # # 构建 Mask
#             # same_pid = pid_matrix.unsqueeze(1) == pid_matrix.unsqueeze(0)
#             # same_part = k_idx.unsqueeze(1) == k_idx.unsqueeze(0)
#             #
#             # pos_mask = same_pid & same_part
#             # --- 在 SIA-SupCon 中增加对称性连边 ---
#             # 假设 8 部位定义: 0:bg, 1:head, 2:l_arm, 3:r_arm, 4:torso, 5:l_leg, 6:r_leg, 7:l_feet, 8:r_feet
#             # 对称对 (idx 从 0 开始计算，对应代码里的 K):
#             # (2, 3), (4, 5), (6, 7) --- 根据你的 preprocess_type 调整索引
#             sym_pairs = [(2, 3), (4, 5), (6, 7)]
#             # 在构建 mask 时：
#             same_pid = pid_matrix.unsqueeze(1) == pid_matrix.unsqueeze(0)
#             same_part = k_idx.unsqueeze(1) == k_idx.unsqueeze(0)
#             # 🌟 创新：将对称部位定义为正样本，让它们“协同进化”，而不是“相互排斥”
#             is_sym = torch.zeros_like(same_part)
#             for (l, r) in sym_pairs:
#                 # 只要是同一个人，且部位互为对称，就标记为对称对
#                 pair_mask = ((k_idx == l) & (k_idx.unsqueeze(1) == r)) | \
#                             ((k_idx == l) & (k_idx.unsqueeze(1) == r))
#                 is_sym = is_sym | pair_mask
#
#             # 🌟 最终的正样本掩码：(同 ID 且 同部位) OR (同 ID 且 对称部位)
#             pos_mask = same_pid & (same_part | is_sym)
#
#
#             diff_pid_same_part = (~same_pid) & same_part
#
#             # 屏蔽掉“不同人、同部位”的无效负样本，保护局部语义空间不被推开
#             # logits = logits.masked_fill(diff_pid_same_part, -1e9)
#             # --- 修复后的代码 ---
#             # 动态获取当前 logits 的最小值边界
#             # float16 的安全最小值约为 -6e4，为了安全我们用 -1e4
#             fill_value = -1e4 if logits.dtype == torch.float16 else -1e9
#             logits = logits.masked_fill(diff_pid_same_part, fill_value)
#
#             exp_logits = torch.exp(logits)
#             denominator = exp_logits.sum(dim=1, keepdim=True)
#             log_prob = logits - torch.log(denominator + 1e-9)
#
#             mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1) / (pos_mask.float().sum(dim=1) + 1e-9)
#             recon_loss = -mean_log_prob_pos.mean().to(original_dtype)
#
#         # ==========================================
#         # 🌟 创新 3: 软输出混合
#         # ==========================================
#         vis_mask_orig = soft_visibility.unsqueeze(-1).to(original_dtype)
#         # 高可见部位保留原生视觉特征，低可见部位大量吸取 VAE 脑补出的文本/视觉融合特征
#         final_features = part_features.detach() * vis_mask_orig + compensated_features * (1.0 - vis_mask_orig)
#
#         # return final_features, dummy_kl, total_loss
#         return final_features, dummy_kl, recon_loss
# class MaskedFeatureCompensator(nn.Module):
#     """
#     基于文本提示引导与软门控的特征推断模块 (Prompt-Guided Feature MAE)
#     集成 SIA-SupCon 语义与身份双重感知对比损失，支持对称部位协同进化。
#     """
#
#     def __init__(self, embed_dim=512, num_heads=8, num_layers=2):
#         super().__init__()
#
#         # 专门用于特征推断的轻量级 Transformer (Feature MAE)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim,
#             nhead=num_heads,
#             dim_feedforward=embed_dim * 2,
#             dropout=0.1,
#             batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         # 兜底用的遮挡占位符 Token (无文本输入时使用)
#         self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         nn.init.normal_(self.mask_token, std=0.02)
#
#         # SupCon 对比损失的温度系数
#         self.tau = 0.07
#
#     def forward(self, part_features, soft_vis, global_features_cond=None, memory_features_cond=None,
#                 teacher_target=None, text_prompts=None, pids=None):
#
#         N, K, D = part_features.size()
#         original_dtype = part_features.dtype
#         weight_dtype = next(self.transformer.parameters()).dtype
#
#         # ==========================================================
#         # 1. 软输入融合与文本先验注入 (Prompt & Soft-Vis)
#         # ==========================================================
#         detached_features = part_features.detach().to(weight_dtype)
#         detached_features = part_features.to(weight_dtype) #2026.9.5.3点修改，为了不截断梯度，让该模块在不影响检索使用原始特征的前提下又能对主模型作指导
#         # #2026.9.5.3点修改，用一个梯度缩放技巧。这样前期 PMFC 自己照常训练，后期再逐渐允许它指导 TDPP，而且 PMFC 前向输入的数值从头到尾完全不变。
#         # alpha = 0: 完全 detach，只训练 PMFC
#         # alpha > 0: 逐渐允许 SIA 梯度回传主网络
#         alpha = getattr(self, "main_grad_scale", 0.0)
#         from IPython import embed;
#         embed();
#         quit()
#
#         part_features_guided = (
#                 part_features.detach()
#                 + alpha * (part_features - part_features.detach())
#         ).to(weight_dtype)
#
#
#
#         vis_weight = soft_vis.unsqueeze(-1).to(weight_dtype)  # 连续可见度 [N, K, 1]
#
#         if text_prompts is not None:
#             # 用该部位的“文字描述”去顶替遮挡区域
#             semantic_prior = text_prompts.to(weight_dtype)
#         else:
#             semantic_prior = self.mask_token.to(weight_dtype).expand(N, K, D)
#
#         # 视觉与文本/Mask 的物理连续混合 (遮挡越严重，文本特征比重越大)
#         input_tokens = detached_features * vis_weight + semantic_prior * (1.0 - vis_weight)
#         # #2026.9.5.3点修改，用一个梯度缩放技巧。这样前期 PMFC 自己照常训练，后期再逐渐允许它指导 TDPP，而且 PMFC 前向输入的数值从头到尾完全不变。
#         input_tokens = (
#                 part_features_guided * vis_weight
#                 + semantic_prior * (1.0 - vis_weight)
#         )
#
#         # ==========================================================
#         # 2. 动态拼接全局与记忆 Prompt
#         # ==========================================================
#         offset = 0
#         prompt_list = []
#         if memory_features_cond is not None:
#             prompt_list.append(memory_features_cond.unsqueeze(1).detach().to(weight_dtype))
#             offset += 1
#
#         if global_features_cond is not None:
#             prompt_list.append(global_features_cond.unsqueeze(1).detach().to(weight_dtype))
#             offset += 1
#
#         if len(prompt_list) > 0:
#             input_tokens = torch.cat(prompt_list + [input_tokens], dim=1)
#
#         # ==========================================================
#         # 3. Transformer 补偿推断 (强行关闭 AMP 避坑)
#         # ==========================================
#         with torch.cuda.amp.autocast(enabled=False):
#             output_tokens = self.transformer(input_tokens)
#
#         # 剥离 Prompt Tokens，取回 K 个脑补出的局部特征
#         compensated_features = output_tokens[:, offset:, :].to(original_dtype)
#
#         # ==========================================================
#         # 4. 🌟 破局核心：SIA-SupCon (对称感知超监督对比损失)
#         # ==========================================================
#         recon_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#         detached_features_orig = part_features.detach()
#
#         if self.training:
#             if teacher_target is not None:
#                 # 场景 A: 有 Teacher (Memory)。此时我们直接强力监督【全身所有部位】！
#                 # 逼迫网络把遮挡部分脑补得像记忆库一样完美。
#                 comp_feat = compensated_features.flatten(0, 1)  # [N*K, D]
#                 real_feat = teacher_target.flatten(0, 1).detach()  # [N*K, D]
#
#                 k_idx = torch.arange(K, device=part_features.device).unsqueeze(0).expand(N, K).flatten()
#                 if pids is not None:
#                     pid_matrix = pids.unsqueeze(1).expand(N, K).flatten()
#                 else:
#                     pid_matrix = torch.arange(N, device=part_features.device).unsqueeze(1).expand(N, K).flatten()
#             else:
#                 # 场景 B: 没有 Teacher。为了防止网络乱猜崩溃，只能自监督那些真实可见的部位。
#                 vis_bool = soft_vis > 0.5
#                 if vis_bool.any():
#                     comp_feat = compensated_features[vis_bool]  # [M, D]
#                     real_feat = detached_features_orig[vis_bool]  # [M, D]
#
#                     k_idx = torch.arange(K, device=part_features.device).unsqueeze(0).expand(N, K)[vis_bool]
#                     if pids is not None:
#                         pid_matrix = pids.unsqueeze(1).expand(N, K)[vis_bool]
#                     else:
#                         pid_matrix = torch.arange(N, device=part_features.device).unsqueeze(1).expand(N, K)[vis_bool]
#                 else:
#                     comp_feat = None  # 极端情况跳过
#
#             # ------------------------------------------------------
#             # 开始计算精准的 SupCon 对比
#             # ------------------------------------------------------
#             if comp_feat is not None and comp_feat.size(0) > 0:
#                 comp_feat_norm = nn.functional.normalize(comp_feat, p=2, dim=-1)
#                 real_feat_norm = nn.functional.normalize(real_feat, p=2, dim=-1)
#
#                 with torch.cuda.amp.autocast(enabled=False):
#                     logits = torch.matmul(comp_feat_norm.float(), real_feat_norm.float().t()) / self.tau  # [M, M]
#
#                     same_pid = pid_matrix.unsqueeze(1) == pid_matrix.unsqueeze(0)
#                     same_part = k_idx.unsqueeze(1) == k_idx.unsqueeze(0)
#
#                     # ------------------------------------------------------
#                     # 💡 引入对称性感知先验 (Symmetry-Aware)
#                     # 假设 K=8 时，对称对为: 左臂(2)-右臂(3), 左腿(4)-右腿(5), 左脚(6)-右脚(7)
#                     # ------------------------------------------------------
#                     is_sym = torch.zeros_like(same_part)
#                     if K == 8:
#                         # from IPython import embed;embed();quit()
#                         sym_pairs = [(2, 3), (4, 5), (6, 7)]
#                         for (l, r) in sym_pairs:
#                             pair_mask = ((k_idx.unsqueeze(1) == l) & (k_idx.unsqueeze(0) == r)) | \
#                                         ((k_idx.unsqueeze(1) == r) & (k_idx.unsqueeze(0) == l))
#                             is_sym = is_sym | pair_mask
#
#                     # 1. 唯一且合法的正样本: (同人 且 同部位) OR (同人 且 对称部位)
#                     pos_mask = same_pid & (same_part | is_sym)
#
#                     # 2. 无效负样本屏蔽: 不同人 且 同部位 (保护 VAE 通用语义空间，不强行推开)
#                     diff_pid_same_part = (~same_pid) & same_part
#
#                     # 动态填充极小值，防止 FP16 下 -1e9 导致溢出报错！
#                     fill_value = -1e4 if logits.dtype == torch.float16 else -1e9
#                     logits = logits.masked_fill(diff_pid_same_part, fill_value)
#
#                     # 3. 极其稳定的 SupCon 计算
#                     logits_max, _ = torch.max(logits, dim=1, keepdim=True)
#                     logits_stable = logits - logits_max.detach()
#
#                     exp_logits = torch.exp(logits_stable)
#                     denominator = exp_logits.sum(dim=1, keepdim=True)
#
#                     log_prob = logits_stable - torch.log(denominator + 1e-9)
#
#                     # 仅对正样本提取概率
#                     mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1) / (pos_mask.float().sum(dim=1) + 1e-9)
#                     recon_loss = -mean_log_prob_pos.mean().to(original_dtype)
#
#         # ==========================================================
#         # 5. 门控融合，软输出
#         # ==========================================================
#         vis_mask_orig = soft_vis.unsqueeze(-1).to(original_dtype)
#         final_features = detached_features_orig * vis_mask_orig + compensated_features * (1.0 - vis_mask_orig)
#
#         dummy_kl = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#
#         return final_features, dummy_kl, recon_loss
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedFeatureCompensator(nn.Module):
    """
    Semantic-Conditioned Variational Feature Compensator (SC-VFC)

    核心设计：
    1. TDPP part feature + visibility + body-part text prompt 构造条件输入；
    2. lightweight Transformer 对 8 个 part token 及 global token 联合建模；
    3. posterior q(z|F,T) 显式建模补偿特征分布；
    4. semantic prior p(z|T) 由 body-part text prompt 定义；
    5. reparameterization 实现真正的 variational inference；
    6. reconstruction + conditional KL + SIA-SupCon 联合监督；
    7. PMFC/VAE 只作为训练期辅助分支，不直接用于最终 retrieval；
    8. main_grad_scale 控制 VAE/SIA 对 TDPP 主特征的反向指导强度。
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

        # ==========================================================
        # 1. Context Transformer
        # ==========================================================
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # ==========================================================
        # 2. Posterior q(z | F, T)
        # ==========================================================
        self.posterior_mu = nn.Linear(embed_dim, latent_dim)
        self.posterior_logvar = nn.Linear(embed_dim, latent_dim)
        print(
            "posterior_logvar weight absmax:",
            self.posterior_logvar.weight.detach().float().abs().max().item()
        )
        print(
            "posterior_logvar weight std:",
            self.posterior_logvar.weight.detach().float().std().item()
        )
        print(
            "posterior_logvar bias min/max:",
            self.posterior_logvar.bias.detach().float().min().item(),
            self.posterior_logvar.bias.detach().float().max().item()
        )

        # ==========================================================
        # 3. Semantic conditional prior p(z | T)
        #
        # 不使用固定 N(0,I)，而由 body-part semantic prompt
        # 学习 part-specific latent prior。
        # ==========================================================
        prior_hidden = max(latent_dim, embed_dim // 4)

        self.prior_encoder = nn.Sequential(
            nn.Linear(embed_dim, prior_hidden),
            nn.GELU(),
            nn.Linear(prior_hidden, latent_dim * 2)
        )

        # ==========================================================
        # 4. Lightweight latent decoder
        #
        # 使用 residual decoder，而不是复杂 decoder，
        # 尽可能降低 VAE 对已有 TDPP 表征的破坏。
        # ==========================================================
        self.latent_to_feature = nn.Linear(
            latent_dim,
            embed_dim
        )

        self.refine = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )

        # 一个可学习但初值很小的 residual scale
        # 保证训练早期输出不会剧烈漂移
        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

        # ==========================================================
        # 5. fallback mask token
        # ==========================================================
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )
        nn.init.normal_(self.mask_token, std=0.02)

        # # ==========================================================
        # # 6. Training-control states
        # # ==========================================================
        #
        # # PMFC -> TDPP gradient scale
        # self.main_grad_scale = 0.0
        #
        # # KL annealing beta
        # self.kl_beta = 0.0
        #
        # self._init_layers()
        # ==========================================================
        # 6. Training-control states
        # ==========================================================
        self.main_grad_scale = 0.0
        self.kl_beta = 0.0
        # [VERSION TOGGLE]: 修复 KL 退火的工程开关 (默认 0：保持论文原版行为)
        self.enable_kl_fix = os.environ.get("PMFC_KL_FIX", "1").strip().lower() in {"1", "true", "yes", "on"}
        if self.enable_kl_fix:
            self.register_buffer('step_counter', torch.tensor(0))

            self.anneal_steps = 5000.0
            self.beta_max = 1.
            print("[KL Fix] Enabled KL annealing with anneal_steps:", self.anneal_steps, "and beta_max:", self.beta_max)
        # 将 CLIP 文本空间对齐到 ReLU/BN 后的视觉部位特征空间
        self.text_align = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # 零初始化残差门控，保证初始阶段完全由文本语义主导，避免破坏先验
        self.text_align_scale = nn.Parameter(torch.tensor(0.1))
        # 可选：极轻量的部位级可学习微调偏移（零初始化，与文本先验协同进化）
        self.prompt_delta = nn.Parameter(torch.zeros(1, 8, embed_dim))

        self._init_layers()

    # ==============================================================
    # initialization
    # ==============================================================

    def _init_layers(self):

        nn.init.xavier_uniform_(self.posterior_mu.weight)
        nn.init.zeros_(self.posterior_mu.bias)

        # logvar 初始尽量靠近小方差
        nn.init.zeros_(self.posterior_logvar.weight)
        nn.init.constant_(self.posterior_logvar.bias, -2.0)

        for m in self.prior_encoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.xavier_uniform_(self.latent_to_feature.weight)
        nn.init.zeros_(self.latent_to_feature.bias)

        # residual refine 最后一层近零初始化，
        # 训练早期保持较保守的 feature perturbation。
        last_linear = self.refine[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    @staticmethod
    def resolve_vae_pretrain_path(explicit_path: str = "", search_root: str = "") -> str:
        """
        自动解析 VAE 预训练权重路径，支持完全关闭：
        - 传 "none" / "off" / "false" / "0"：明确跳过预训练，保持随机初始化
        - 传具体文件路径：直接使用该路径
        - 传 "auto" 或留空且开启自动探测：扫描 search_root 下修改时间最新的 *best*.pth*
        """
        env_val = os.environ.get("PMFC_VAE_PRETRAIN_CKPT", None)
        raw_val = (env_val if env_val is not None else explicit_path).strip()

        if raw_val.lower() in {"", "none", "off", "false", "0"}:
            return ""

        if raw_val.lower() != "auto":
            return raw_val if os.path.exists(raw_val) else ""

        # 自动扫描模式：默认在项目 torchreid/logs 下找最新的 best 权重
        if not search_root:
            this_dir = os.path.dirname(os.path.abspath(__file__))  # torchreid/models
            torchreid_dir = os.path.dirname(this_dir)  # torchreid
            search_root = os.path.join(torchreid_dir, "logs")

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
            print(f"[SC-VFC] Warning: no shape-matched vae_compensator keys found in {ckpt_path}; keeping random init.")
            return

        missing, unexpected = self.load_state_dict(valid_state, strict=strict)
        print(
            f"[SC-VFC] Loaded {len(valid_state)}/{len(model_state)} pretrained tensors from: {ckpt_path} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    # ==============================================================
    # controlled gradient
    # ==============================================================

    def _guided_feature(self, x):
        """
        Forward:
            value == x

        Backward:
            gradient multiplied by alpha

        alpha = 0:
            VAE learns, TDPP does not receive VAE/SIA gradient

        alpha > 0:
            auxiliary gradient gradually reaches TDPP
        """

        alpha = float(self.main_grad_scale)

        x_detach = x.detach()

        return (
            x_detach
            + alpha * (x - x_detach)
        )

    # ==============================================================
    # reparameterization
    # ==============================================================

    def _reparameterize(self, mu, logvar):

        if not self.training:
            # deterministic inference / diagnostic
            return mu

        std = torch.exp(0.5 * logvar)

        eps = torch.randn_like(std)

        return mu + eps * std

    # ==============================================================
    # conditional KL
    # ==============================================================

    # def _conditional_kl(
    #     self,
    #     mu_q,
    #     logvar_q,
    #     mu_p,
    #     logvar_p,
    #     soft_vis
    # ):
    #
    #     var_q = torch.exp(logvar_q)
    #     var_p = torch.exp(logvar_p)
    #
    #     # KL(q || p)
    #     kl_dim = 0.5 * (
    #         logvar_p
    #         - logvar_q
    #         + (
    #             var_q
    #             + (mu_q - mu_p).pow(2)
    #         ) / (var_p + 1e-8)
    #         - 1.0
    #     )
    #
    #     # ----------------------------------------------------------
    #     # free bits
    #     # 防止 posterior collapse
    #     # ----------------------------------------------------------
    #     if self.free_bits > 0:
    #         kl_dim = torch.clamp(
    #             kl_dim,
    #             min=self.free_bits
    #         )
    #
    #     # [N,K]
    #     kl_part = kl_dim.mean(dim=-1)
    #
    #     # ----------------------------------------------------------
    #     # visibility-aware weighting
    #     #
    #     # 不可见部位：
    #     # 更依赖 semantic prior
    #     #
    #     # 可见部位：
    #     # 仍需一定 KL，保持 latent space 稳定
    #     # ----------------------------------------------------------
    #     vis = soft_vis.float()
    #
    #     kl_weight = (
    #         0.25 * vis
    #         + 1.0 * (1.0 - vis)
    #     )
    #
    #     kl_loss = (
    #         kl_part * kl_weight
    #     ).sum() / (
    #         kl_weight.sum() + 1e-6
    #     )
    #
    #     return kl_loss
    def _conditional_kl(
            self,
            mu_q,
            logvar_q,
            mu_p,
            logvar_p,
            soft_vis
    ):

        with torch.cuda.amp.autocast(enabled=False):
            mu_q = mu_q.float()
            logvar_q = logvar_q.float()
            mu_p = mu_p.float()
            logvar_p = logvar_p.float()

            var_q = torch.exp(logvar_q)
            var_p = torch.exp(logvar_p)

            kl_dim = 0.5 * (
                    logvar_p
                    - logvar_q
                    + (
                            var_q
                            + (mu_q - mu_p).pow(2)
                    ) / (var_p + 1e-8)
                    - 1.0
            )

            if self.free_bits > 0:
                kl_dim = torch.clamp(
                    kl_dim,
                    min=self.free_bits
                )

            kl_part = kl_dim.mean(dim=-1)

            vis = soft_vis.float()

            kl_weight = (
                    0.25 * vis
                    + 1.0 * (1.0 - vis)
            )

            kl_loss = (
                              kl_part * kl_weight
                      ).sum() / (
                              kl_weight.sum() + 1e-6
                      )

        return kl_loss

    # ==============================================================
    # feature reconstruction
    # ==============================================================

    # def _reconstruction_loss(
    #     self,
    #     compensated_features,
    #     target_features,
    #     soft_vis
    # ):
    #     """
    #     对可见 part 建立可靠 reconstruction target。
    #
    #     使用：
    #         cosine loss
    #     +
    #         small smooth-L1 loss
    #
    #     cosine 保证 representation direction，
    #     smooth-L1 防止 feature scale 完全漂移。
    #     """
    #
    #     visible = soft_vis > 0.5
    #     # visible = soft_vis > 0.2
    #
    #     if not visible.any():
    #         return compensated_features.sum() * 0.0
    #
    #     pred = compensated_features[visible].float()
    #     target = target_features.detach()[visible].float()
    #
    #     pred_norm = F.normalize(pred, dim=-1)
    #     target_norm = F.normalize(target, dim=-1)
    #
    #     cosine_loss = (
    #         1.0
    #         - (pred_norm * target_norm).sum(dim=-1)
    #     ).mean()
    #
    #     smooth_loss = F.smooth_l1_loss(
    #         pred,
    #         target
    #     )
    #
    #     # representation direction 为主
    #     recon_loss = (
    #         cosine_loss
    #         + 0.1 * smooth_loss
    #     )
    #
    #     return recon_loss.to(
    #         compensated_features.dtype
    #     )
    def _reconstruction_loss(
            self,
            compensated_features,
            target_features,
            soft_vis
    ):
        """
        对可见 part 建立可靠 reconstruction target。

        使用：
            cosine loss
        +
            small smooth-L1 loss

        cosine 保证 representation direction，
        smooth-L1 防止 feature scale 完全漂移。
        """

        # ==========================================================
        # MODIFICATION 1: visibility threshold
        #
        # 原始版本：
        # visible = soft_vis > 0.5
        #
        # 当前版本：
        # 只过滤极低可信度 part，
        # 其余 part 通过 soft_vis 控制 reconstruction 强度。
        # ==========================================================

        # visible = soft_vis > 0.5
        visible = soft_vis > 0.2

        if not visible.any():
            return compensated_features.sum() * 0.0

        pred = compensated_features[visible].float()

        target = (
            target_features
                .detach()[visible]
                .float()
        )

        # ==========================================================
        # MODIFICATION 2: visibility-aware reconstruction weight
        #
        # detach：
        # reconstruction loss 只使用 visibility 作为置信度，
        # 不允许 reconstruction 反向操纵 visibility。
        # ==========================================================

        weight = (
            soft_vis[visible]
                .detach()
                .float()
        )

        # ==========================================================
        # cosine reconstruction
        # ==========================================================

        pred_norm = F.normalize(
            pred,
            dim=-1
        )

        target_norm = F.normalize(
            target,
            dim=-1
        )

        # 原始版本：
        #
        # cosine_loss = (
        #     1.0
        #     - (pred_norm * target_norm).sum(dim=-1)
        # ).mean()

        cosine_loss_per_part = (
                1.0
                - (pred_norm * target_norm).sum(dim=-1)
        )

        cosine_loss = (
                (
                        cosine_loss_per_part
                        * weight
                ).sum()
                /
                (weight.sum() + 1e-12)
        )

        # ==========================================================
        # smooth-L1 reconstruction
        # ==========================================================

        # 原始版本：
        #
        # smooth_loss = F.smooth_l1_loss(
        #     pred,
        #     target
        # )

        # 先得到每一个 feature dimension 的 loss
        smooth_loss_per_dim = F.smooth_l1_loss(
            pred,
            target,
            reduction="none"
        )

        # [num_visible, D]
        #        ↓
        # [num_visible]
        smooth_loss_per_part = (
            smooth_loss_per_dim.mean(dim=-1)
        )

        smooth_loss = (
                (
                        smooth_loss_per_part
                        * weight
                ).sum()
                /
                (weight.sum() + 1e-12)
        )

        # ==========================================================
        # representation direction 为主
        # ==========================================================

        recon_loss = (
                cosine_loss
                + 0.1 * smooth_loss
        )

        return recon_loss.to(
            compensated_features.dtype
        )

    # ==============================================================
    # SIA-SupCon
    # ==============================================================
    def _sia_supcon_loss(
            self,
            compensated_features,
            reference_features,
            soft_vis,
            pids,
            teacher_target=None
    ):

        N, K, D = compensated_features.shape
        device = compensated_features.device

        # ----------------------------------------------------------
        # target/reference selection
        # ----------------------------------------------------------
        if teacher_target is not None:

            comp_feat = compensated_features.flatten(0, 1)

            real_feat = (
                teacher_target
                    .detach()
                    .flatten(0, 1)
            )

            k_idx = (
                torch.arange(K, device=device)
                    .unsqueeze(0)
                    .expand(N, K)
                    .flatten()
            )

            if pids is not None:
                pid_idx = (
                    pids.unsqueeze(1)
                        .expand(N, K)
                        .flatten()
                )
            else:
                pid_idx = (
                    torch.arange(N, device=device)
                        .unsqueeze(1)
                        .expand(N, K)
                        .flatten()
                )

            # teacher_target 存在时，teacher 可以为所有 part 提供监督，
            # 因此这里不使用 visibility weighting。
            sia_weight = None

        else:

            # ==========================================================
            # MODIFICATION 1
            #
            # 原始版本：
            #
            #     visible = soft_vis > 0.5
            #
            # 修改版本：
            #     降低硬阈值，只过滤极低可信度 part。
            #
            # 如果实验效果不好，只需改回：
            #
            #     visible = soft_vis > 0.5
            #
            # ==========================================================
            visible = soft_vis > 0.2

            if not visible.any():
                return compensated_features.sum() * 0.0

            comp_feat = compensated_features[visible]

            real_feat = (
                reference_features
                    .detach()[visible]
            )

            k_idx = (
                torch.arange(K, device=device)
                    .unsqueeze(0)
                    .expand(N, K)
            )[visible]

            if pids is not None:
                pid_idx = (
                    pids.unsqueeze(1)
                        .expand(N, K)
                )[visible]
            else:
                pid_idx = (
                    torch.arange(N, device=device)
                        .unsqueeze(1)
                        .expand(N, K)
                )[visible]

            # ==========================================================
            # MODIFICATION 2
            #
            # 保留 soft visibility 作为 SIA anchor confidence。
            #
            # 例如：
            #   soft_vis = 0.9 -> 强监督
            #   soft_vis = 0.5 -> 中等监督
            #   soft_vis = 0.2 -> 弱监督
            #
            # detach：
            #   SIA 不反向修改 soft_vis / visibility branch，
            #   与原来的 hard threshold 行为保持一致。
            #
            # 如果需要完全回退，可以删除 sia_weight，
            # 并恢复最后：
            #
            #     loss = -mean_log_prob_pos[valid_anchor].mean()
            #
            # ==========================================================
            sia_weight = (
                soft_vis[visible]
                    .detach()
                    .float()
            )

        if comp_feat.numel() == 0:
            return compensated_features.sum() * 0.0

        # ==========================================================
        # SIA similarity calculation
        # 强制使用 FP32，避免 AMP/FP16 下 masked_fill、exp、log 溢出
        # ==========================================================

        comp_feat_norm = F.normalize(
            comp_feat.float(),
            p=2,
            dim=-1
        )

        real_feat_norm = F.normalize(
            real_feat.float(),
            p=2,
            dim=-1
        )

        # 明确计算 FP32 similarity
        with torch.cuda.amp.autocast(enabled=False):
            logits = torch.matmul(
                comp_feat_norm.float(),
                real_feat_norm.float().t()
            ) / float(self.tau)

        # 再强制一次 FP32。
        logits = logits.float()

        same_pid = (
                pid_idx.unsqueeze(1)
                == pid_idx.unsqueeze(0)
        )

        same_part = (
                k_idx.unsqueeze(1)
                == k_idx.unsqueeze(0)
        )

        # ==========================================================
        # Symmetry mask
        # ==========================================================

        is_sym = torch.zeros_like(
            same_part,
            dtype=torch.bool
        )

        if K == 8:

            sym_pairs = [
                (1, 2),  # left_arm <-> right_arm
                (4, 5),  # left_leg <-> right_leg
                (6, 7),  # left_feet <-> right_feet
            ]

            row_part = k_idx.unsqueeze(1)
            col_part = k_idx.unsqueeze(0)

            for l, r in sym_pairs:
                pair_mask = (
                        ((row_part == l) & (col_part == r))
                        |
                        ((row_part == r) & (col_part == l))
                )

                is_sym = is_sym | pair_mask

        # ==========================================================
        # Positive / valid masks
        # ==========================================================

        # same-ID + same/symmetric part
        pos_mask = (
                same_pid
                &
                (same_part | is_sym)
        )

        # # 不同 ID、相同 body part 不作为强 negative
        # diff_pid_same_part = (
        #         (~same_pid)
        #         &
        #         same_part
        # )
        #
        # valid_mask = ~diff_pid_same_part
        #
        # # ==========================================================
        # # Stable masked SupCon
        # # ==========================================================
        #
        # masked_logits = logits.masked_fill(
        #     ~valid_mask,
        #     -1e9
        # )
        masked_logits=logits
        logits_max = (
            masked_logits
                .max(dim=1, keepdim=True)
                .values
        )

        logits_stable = (
                logits
                - logits_max.detach()
        )

        # exp_logits = (
        #         torch.exp(logits_stable)
        #         * valid_mask.float()
        # )
        exp_logits = (
                torch.exp(logits_stable)
        )
        denominator = (
                exp_logits.sum(
                    dim=1,
                    keepdim=True
                )
                + 1e-12
        )

        log_prob = (
                logits_stable
                - torch.log(denominator)
        )

        pos_count = (
            pos_mask.float()
                .sum(dim=1)
        )

        valid_anchor = pos_count > 0

        if not valid_anchor.any():
            return compensated_features.sum() * 0.0

        mean_log_prob_pos = (
                (
                        pos_mask.float()
                        * log_prob
                ).sum(dim=1)
                /
                (pos_count + 1e-12)
        )

        # ==========================================================
        # MODIFICATION 2
        # visibility-aware SIA loss
        # ==========================================================

        if sia_weight is not None:

            # teacher_target=None：
            # 使用 soft visibility 调整不同 anchor 的监督强度。
            #
            # 注意这里仍然只对 valid_anchor 进行 loss 计算。
            weight = sia_weight[valid_anchor]

            anchor_loss = (
                -mean_log_prob_pos[valid_anchor]
            )

            loss = (
                    (anchor_loss * weight).sum()
                    /
                    (weight.sum() + 1e-12)
            )

        else:

            # teacher_target 存在时保持原始行为。
            loss = (
                -mean_log_prob_pos[
                    valid_anchor
                ].mean()
            )

        return loss.to(
            compensated_features.dtype
        )

    # ==============================================================
    # forward
    # ==============================================================

    def forward(
        self,
        part_features,
        soft_vis,
        global_features_cond=None,
        memory_features_cond=None,
        teacher_target=None,
        text_prompts=None,
        pids=None
    ):

        N, K, D = part_features.shape

        assert D == self.embed_dim

        original_dtype = part_features.dtype

        weight_dtype = next(
            self.transformer.parameters()
        ).dtype

        # ==========================================================
        # 1. PMFC -> TDPP controlled gradient
        # ==========================================================

        guided_features = (
            self._guided_feature(
                part_features
            ).to(weight_dtype)
        )

        reference_features = (
            part_features.detach()
        )

        vis_weight = (
            soft_vis
            .unsqueeze(-1)
            .to(weight_dtype)
        )

        # # ==========================================================
        # # 2. body-part semantic prior
        # # ==========================================================
        #
        # if text_prompts is not None:
        #
        #     # 当前设计中：
        #     # VAE 不反向修改 PromptLearner
        #     semantic_prior = (
        #         text_prompts
        #         .detach()
        #         .to(weight_dtype)
        #     )
        if text_prompts is not None:
            raw_text = text_prompts.detach().to(weight_dtype)
            # 文本先验为主干 + 轻量非线性空间对齐 + 部位级残差微调
            aligned_text = raw_text + self.text_align_scale * self.text_align(raw_text)
            if raw_text.size(1) == self.prompt_delta.size(1):
                semantic_prior = aligned_text + self.prompt_delta.to(weight_dtype)
            else:
                semantic_prior = aligned_text
        else:

            semantic_prior = (
                self.mask_token
                .to(weight_dtype)
                .expand(N, K, D)
            )

        # ==========================================================
        # 3. visibility-conditioned token construction
        # ==========================================================

        part_tokens = (
            guided_features * vis_weight
            +
            semantic_prior
            * (1.0 - vis_weight)
        )

        # ==========================================================
        # 4. prepend context
        # ==========================================================

        prompt_list = []

        # compatibility only
        if memory_features_cond is not None:

            prompt_list.append(
                memory_features_cond
                .unsqueeze(1)
                .detach()
                .to(weight_dtype)
            )

        if global_features_cond is not None:

            prompt_list.append(
                global_features_cond
                .unsqueeze(1)
                .detach()
                .to(weight_dtype)
            )

        offset = len(prompt_list)

        if offset > 0:

            input_tokens = torch.cat(
                prompt_list + [part_tokens],
                dim=1
            )

        else:

            input_tokens = part_tokens

        # ==========================================================
        # 5. Transformer context modeling
        # ==========================================================

        with torch.cuda.amp.autocast(
            enabled=False
        ):

            hidden = self.transformer(
                input_tokens.float()
            )

        part_hidden = hidden[
            :,
            offset:,
            :
        ]

        # ==========================================================
        # 6. posterior q(z|F,T)
        # ==========================================================

        mu_q = self.posterior_mu(
            part_hidden
        )

        # logvar_q = (
        #     self.posterior_logvar(
        #         part_hidden
        #     )
        #     .clamp(
        #         self.logvar_min,
        #         self.logvar_max
        #     )
        # )
        # ============================================================
        # VAE logvar 诊断：必须放在实际 posterior_logvar 前向位置
        # ============================================================
        logvar_raw = self.posterior_logvar(part_hidden)

        logvar_q = logvar_raw.clamp(
            self.logvar_min,
            self.logvar_max
        )

        if (
                not self.training
                and os.environ.get("DEBUG_VAE_CONF", "0") == "1"
        ):
            with torch.no_grad():

                def _stats(name, x):
                    x = x.detach().float()
                    finite = x[torch.isfinite(x)]

                    print(f"\n[{name}]")
                    print("shape:", tuple(x.shape))

                    if finite.numel() == 0:
                        print("ERROR: no finite values")
                        return

                    print("min:", finite.min().item())
                    print("max:", finite.max().item())
                    print("mean:", finite.mean().item())
                    print("std:", finite.std(unbiased=False).item())
                    print("absmax:", finite.abs().max().item())

                print("\n========== SAME-FORWARD LOGVAR DEBUG ==========")

                # 确认诊断的是哪个模块实例
                print("id(self):", id(self))
                print("id(posterior_logvar):", id(self.posterior_logvar))
                print("self.training:", self.training)
                print(
                    "clamp min/max:",
                    self.logvar_min,
                    self.logvar_max
                )

                # 1. 进入方差预测头的真实输入
                _stats("part_hidden", part_hidden)

                # 2. 同一前向传播中的当前参数
                _stats(
                    "posterior_logvar.weight",
                    self.posterior_logvar.weight
                )
                _stats(
                    "posterior_logvar.bias",
                    self.posterior_logvar.bias
                )

                # 3. 线性层实际输出，尚未 clamp
                _stats("logvar_raw BEFORE clamp", logvar_raw)

                # 4. 实际参与 VAE 后续计算的 logvar_q
                _stats("logvar_q AFTER clamp", logvar_q)

                # 5. 检查 clamp 究竟改变了多少输出
                raw32 = logvar_raw.detach().float()
                q32 = logvar_q.detach().float()

                print(
                    "\nmax |raw - clamped|:",
                    (raw32 - q32).abs().max().item()
                )

                print(
                    "fraction raw <= clamp_min:",
                    (raw32 <= self.logvar_min)
                        .float().mean().item()
                )
                print(
                    "fraction raw >= clamp_max:",
                    (raw32 >= self.logvar_max)
                        .float().mean().item()
                )

                # 6. 查看第一个样本的各部位输出
                # 每个部位分别打印 latent 维度上的均值和标准差
                if logvar_q.ndim == 3 and logvar_q.shape[0] > 0:

                    for name, x in [
                        ("part_hidden", part_hidden),
                        ("logvar_raw", logvar_raw),
                        ("logvar_q", logvar_q),
                    ]:
                        x0 = x[0].detach().float()

                        print(f"\n{name}, sample 0:")
                        print(
                            "mean per part:",
                            x0.mean(dim=-1).cpu().tolist()
                        )
                        print(
                            "std per part:",
                            x0.std(dim=-1, unbiased=False).cpu().tolist()
                        )

                # 7. 同一次 forward 下，重新计算 uncertainty
                U_debug = torch.exp(logvar_q.detach().float()).mean(dim=-1)

                _stats("uncertainty from current logvar_q", U_debug)

                if U_debug.ndim == 2:
                    U_range_debug = (
                            U_debug.max(dim=1).values
                            - U_debug.min(dim=1).values
                    )

                    _stats(
                        "uncertainty range across parts",
                        U_range_debug
                    )

                print("========== END SAME-FORWARD DEBUG ==========\n")

        # ==========================================================
        # 7. semantic conditional prior p(z|T)
        # ==========================================================

        prior_stats = self.prior_encoder(
            semantic_prior.float()
        )

        mu_p, logvar_p = torch.chunk(
            prior_stats,
            chunks=2,
            dim=-1
        )

        logvar_p = logvar_p.clamp(
            self.logvar_min,
            self.logvar_max
        )

        # ==========================================================
        # 8. variational sampling
        # ==========================================================

        z = self._reparameterize(
            mu_q,
            logvar_q
        )

        # ==========================================================
        # 9. latent decoding
        #
        # residual-style feature compensation
        # ==========================================================

        base_feature = self.latent_to_feature(z)

        refinement = self.refine(
            base_feature
        )

        compensated_features = (
            base_feature
            +
            self.residual_scale
            * refinement
        )

        compensated_features = (
            compensated_features
            .to(original_dtype)
        )

        # ==========================================================
        # 10. conditional KL
        # ==========================================================

        raw_kl_loss = self._conditional_kl(
            mu_q,
            logvar_q,
            mu_p,
            logvar_p,
            soft_vis
        )

        kl_loss = (
            float(self.kl_beta)
            * raw_kl_loss
        ).to(original_dtype)

        # ==========================================================
        # 11. visible-part feature reconstruction
        # ==========================================================

        recon_loss = self._reconstruction_loss(
            compensated_features,
            reference_features,
            soft_vis
        )

        # ==========================================================
        # 12. SIA-SupCon
        # ==========================================================

        sia_loss = self._sia_supcon_loss(
            compensated_features,
            reference_features,
            soft_vis,
            pids,
            teacher_target=teacher_target
        )

        # ==========================================================
        # 13. compatibility output
        #
        # IMPORTANT:
        # final_features 不用于最终 retrieval。
        # ==========================================================

        vis_mask = (
            soft_vis
            .unsqueeze(-1)
            .to(original_dtype)
        )

        final_features = (
            reference_features
            * vis_mask
            +
            compensated_features
            * (1.0 - vis_mask)
        )
        # #===原代码===
        # return (
        #     final_features,
        #     kl_loss,
        #     recon_loss,
        #     sia_loss
        # )
        # # === 替换为以下代码 ===
        # # 1. 提取 VAE 生成的方差（不确定性），并在特征维度 D 上求平均
        # uncertainty = torch.exp(logvar_q).mean(dim=-1)  # 形状: [N, K]
        # # 2. 将不确定性反向映射为 0~1 的置信度 (方差越大，置信度越趋近于 0)
        # vae_confidence = torch.exp(-uncertainty)
        # === 修改 _reparameterize 或 forward 最后的置信度计算 ===

        # 1. 提取不确定性（方差均值）
        uncertainty = torch.exp(logvar_q).mean(dim=-1)  # [N, K]
        # 2. 🚀 Min-Max 对比度拉伸（极其关键）
        # 将同一张图片中，K个部位的不确定性拉伸到 0~1 的极端对比度
        u_min = uncertainty.min(dim=1, keepdim=True)[0]
        u_max = uncertainty.max(dim=1, keepdim=True)[0]
        uncertainty_norm = (uncertainty - u_min) / (u_max - u_min + 1e-6)

        # 3. 计算置信度：最不确定的部位必然为 0，最确定的部位必然为 1
        vae_confidence = 1.0 - uncertainty_norm  # [N, K]
        if not self.training and os.environ.get("DEBUG_VAE_CONF", "0") == "1":
            with torch.no_grad():

                # ============================================================
                # 0. 准备诊断数据
                # ============================================================
                U = uncertainty.detach().float()
                logvar = logvar_q.detach().float()
                norm = uncertainty_norm.detach().float()
                conf = vae_confidence.detach().float()

                weight = self.posterior_logvar.weight.detach().float()
                bias = self.posterior_logvar.bias.detach().float()

                batch_size = U.shape[0]
                num_parts = U.shape[1]

                U_min = U.min(dim=1, keepdim=True).values
                U_max = U.max(dim=1, keepdim=True).values
                U_range_matrix = U_max - U_min
                U_range = U_range_matrix.squeeze(1)

                # 按当前源码中的公式重新计算，仅用于核对
                norm_check = (
                        (U - U_min) /
                        (U_range_matrix + 1e-6)
                )
                conf_check = 1.0 - norm

                # ============================================================
                # 1. 通用统计函数
                # ============================================================
                def _diag_stats(name, tensor):
                    x = tensor.detach().float()
                    finite_mask = torch.isfinite(x)
                    finite_values = x[finite_mask]

                    total_count = x.numel()
                    finite_count = finite_values.numel()
                    finite_ratio = finite_count / max(total_count, 1)

                    print(f"\n[{name}]")
                    print("  shape:", tuple(x.shape))
                    print(
                        f"  finite: {finite_count}/{total_count} "
                        f"({finite_ratio:.6%})"
                    )

                    if finite_count == 0:
                        print("  ERROR: no finite values")
                        return

                    print(f"  min:    {finite_values.min().item():.12g}")
                    print(f"  max:    {finite_values.max().item():.12g}")
                    print(f"  mean:   {finite_values.mean().item():.12g}")
                    print(
                        f"  std:    "
                        f"{finite_values.std(unbiased=False).item():.12g}"
                    )
                    print(
                        f"  absmax: "
                        f"{finite_values.abs().max().item():.12g}"
                    )
                    print(
                        f"  zero_fraction (|x|<=1e-12): "
                        f"{(finite_values.abs() <= 1e-12).float().mean().item():.6%}"
                    )

                # ============================================================
                # 2. 总体运行状态
                # ============================================================
                print("\n")
                print("=" * 72)
                print("VAE CONFIDENCE FULL DIAGNOSTIC")
                print("=" * 72)

                print("model.training:", self.training)
                print("batch_size:", batch_size)
                print("num_parts:", num_parts)
                print("logvar_q.ndim:", logvar.ndim)
                print(
                    "posterior_logvar.weight.requires_grad:",
                    self.posterior_logvar.weight.requires_grad
                )
                print(
                    "posterior_logvar.bias.requires_grad:",
                    self.posterior_logvar.bias.requires_grad
                )

                # ============================================================
                # 3. posterior_logvar 层参数：判断是否仍接近初始化状态
                # ============================================================
                _diag_stats("posterior_logvar.weight", weight)
                _diag_stats("posterior_logvar.bias", bias)

                print(
                    "\nposterior_logvar.weight L2 norm:",
                    weight.norm().item()
                )
                print(
                    "posterior_logvar.bias L2 norm:",
                    bias.norm().item()
                )

                # ============================================================
                # 4. logvar_q：检查后验方差预测是否有变化
                # ============================================================
                _diag_stats("logvar_q", logvar)

                print(
                    "\nlogvar_q dimensions:",
                    tuple(logvar.shape)
                )

                if logvar.ndim == 3:
                    # 假设形状为 [batch, parts, latent_dim]
                    logvar_mean_per_part = logvar.mean(dim=(0, 2))
                    logvar_std_per_part = logvar.std(
                        dim=(0, 2), unbiased=False
                    )

                    logvar_latent_std_per_part = (
                        logvar.std(dim=-1, unbiased=False).mean(dim=0)
                    )

                    print("\nlogvar_q statistics by part (whole batch):")
                    for k in range(num_parts):
                        print(
                            f"  part {k}: "
                            f"mean={logvar_mean_per_part[k].item():.12g}, "
                            f"std={logvar_std_per_part[k].item():.12g}, "
                            f"mean_latent_std="
                            f"{logvar_latent_std_per_part[k].item():.12g}"
                        )

                # ============================================================
                # 5. uncertainty：Min-Max 归一化之前的数据
                # ============================================================
                _diag_stats("uncertainty U = exp(logvar_q).mean(dim=-1)", U)

                print("\nuncertainty range across parts, per image:")
                print("  min:", U_range.min().item())
                print("  mean:", U_range.mean().item())
                print("  median:", U_range.median().item())
                print("  max:", U_range.max().item())

                for threshold in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
                    fraction = (
                        (U_range < threshold).float().mean().item()
                    )
                    print(
                        f"  fraction with U_range < {threshold:g}: "
                        f"{fraction:.6%}"
                    )

                print(
                    "\nuncertainty absolute min per image, "
                    "mean across batch:",
                    U_min.mean().item()
                )
                print(
                    "uncertainty absolute max per image, "
                    "mean across batch:",
                    U_max.mean().item()
                )

                # ============================================================
                # 6. uncertainty 按部位统计：不同部位是否真正不同
                # ============================================================
                print("\nuncertainty statistics by part (whole batch):")

                for k in range(num_parts):
                    part_u = U[:, k]

                    print(
                        f"  part {k}: "
                        f"mean={part_u.mean().item():.12g}, "
                        f"std={part_u.std(unbiased=False).item():.12g}, "
                        f"min={part_u.min().item():.12g}, "
                        f"max={part_u.max().item():.12g}"
                    )

                # ============================================================
                # 7. 归一化和 confidence：检查是不是被公式压成全 1
                # ============================================================
                _diag_stats("uncertainty_norm", norm)
                _diag_stats("actual vae_confidence", conf)
                _diag_stats("recomputed norm_check", norm_check)
                _diag_stats("recomputed conf_check = 1 - norm", conf_check)

                print("\nformula consistency:")
                print(
                    "  max |uncertainty_norm - norm_check|:",
                    (norm - norm_check).abs().max().item()
                )
                print(
                    "  max |vae_confidence - (1 - uncertainty_norm)|:",
                    (conf - conf_check).abs().max().item()
                )

                print("\nconfidence values close to 1:")
                for threshold in (1e-8, 1e-6, 1e-4, 1e-3):
                    fraction = (
                        ((1.0 - conf).abs() < threshold)
                            .float()
                            .mean()
                            .item()
                    )
                    print(
                        f"  fraction with |confidence - 1| < {threshold:g}: "
                        f"{fraction:.6%}"
                    )

                # ============================================================
                # 8. 每个部位的 norm / confidence 统计
                # ============================================================
                print("\nnormalized uncertainty and confidence by part:")

                for k in range(num_parts):
                    print(
                        f"  part {k}: "
                        f"U_mean={U[:, k].mean().item():.12g}, "
                        f"norm_mean={norm[:, k].mean().item():.12g}, "
                        f"norm_std={norm[:, k].std(unbiased=False).item():.12g}, "
                        f"conf_mean={conf[:, k].mean().item():.12g}, "
                        f"conf_std={conf[:, k].std(unbiased=False).item():.12g}"
                    )

                # ============================================================
                # 9. 打印前 4 张图像的逐部位结果
                # ============================================================
                n_show = min(4, batch_size)

                print(f"\nfirst {n_show} samples, values by part:")

                for i in range(n_show):
                    print(f"\n  sample {i}:")
                    print(
                        "    uncertainty:",
                        [f"{v:.12g}" for v in U[i].cpu().tolist()]
                    )
                    print(
                        "    U_min:",
                        f"{U_min[i, 0].item():.12g}"
                    )
                    print(
                        "    U_max:",
                        f"{U_max[i, 0].item():.12g}"
                    )
                    print(
                        "    U_range:",
                        f"{U_range[i].item():.12g}"
                    )
                    print(
                        "    uncertainty_norm:",
                        [f"{v:.12g}" for v in norm[i].cpu().tolist()]
                    )
                    print(
                        "    vae_confidence:",
                        [f"{v:.12g}" for v in conf[i].cpu().tolist()]
                    )

                    if logvar.ndim == 3:
                        print(
                            "    mean logvar_q per part:",
                            [
                                f"{v:.12g}"
                                for v in logvar[i].mean(dim=-1).cpu().tolist()
                            ]
                        )

                # # ==========================================================
                # # 10. conditional KL
                # # ==========================================================
                # # [VERSION TOGGLE]: 仅在开启修复时，动态计算 kl_beta
                # if self.training and self.enable_kl_fix:
                #     current_step = self.step_counter.item()
                #     self.kl_beta = self.beta_max * min(1.0, current_step / self.anneal_steps)
                #     self.step_counter += 1
                if self.training and getattr(self, "enable_kl_fix", False):
                    current_step = float(self.step_counter.item())
                    self.kl_beta = float(self.beta_max) * min(1.0, current_step / max(float(self.anneal_steps), 1.0))
                    self.step_counter += 1

                raw_kl_loss = self._conditional_kl(
                    mu_q,
                    logvar_q,
                    mu_p,
                    logvar_p,
                    soft_vis
                )

                kl_loss = (
                        float(self.kl_beta) * raw_kl_loss
                ).to(original_dtype)
                # ============================================================
                # 11. 可选：打印所有样本的完整张量
                # 默认关闭，避免验证集日志过长
                # 设置 DEBUG_VAE_CONF_FULL=1 后开启
                # ============================================================
                if os.environ.get("DEBUG_VAE_CONF_FULL", "0") == "1":
                    print("\nFULL uncertainty tensor:")
                    print(U.cpu())

                    print("\nFULL uncertainty_norm tensor:")
                    print(norm.cpu())

                    print("\nFULL vae_confidence tensor:")
                    print(conf.cpu())

                    print("\nFULL logvar_q tensor:")
                    print(logvar.cpu())

                print("\n" + "=" * 72)
                print("END VAE CONFIDENCE FULL DIAGNOSTIC")
                print("=" * 72 + "\n")
        return (
            final_features,
            kl_loss,
            recon_loss,
            sia_loss,
            vae_confidence  # <--- 新增这一个返回值
        )





# class MaskedFeatureCompensator(nn.Module):
#     """
#     真正的 β-VAE (变分信息瓶颈) + Transformer 特征推断模块
#     """
#
#     def __init__(self, embed_dim=512, latent_dim=128, num_heads=8, enc_layers=2, dec_layers=1):
#         super().__init__()
#
#         # ==========================================
#         # 1. 编码器 (Encoder): 负责上下文融合
#         # ==========================================
#         enc_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim,
#             nhead=num_heads,
#             dim_feedforward=embed_dim * 2,
#             dropout=0.1,
#             batch_first=True
#         )
#         self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
#
#         # ==========================================
#         # 2. 变分信息瓶颈 (Variational Bottleneck)
#         # 将 512维 强制压缩到 latent_dim (128维)
#         # ==========================================
#         self.fc_mu = nn.Linear(embed_dim, latent_dim)
#         self.fc_logvar = nn.Linear(embed_dim, latent_dim)
#
#         # ==========================================
#         # 3. 解码器 (Decoder): 负责从潜空间恢复特征
#         # ==========================================
#         self.fc_dec = nn.Linear(latent_dim, embed_dim)
#         dec_layer = nn.TransformerEncoderLayer(
#             d_model=embed_dim,
#             nhead=num_heads,
#             dim_feedforward=embed_dim * 2,
#             dropout=0.1,
#             batch_first=True
#         )
#         self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_layers)
#
#         # 遮挡部位的占位符 Token
#         self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         nn.init.normal_(self.mask_token, std=0.02)
#
#         # 损失超参数
#         self.tau = 0.07
#
#         # ==========================================
#         # 4. 🚀 顶级工程技巧：内置 KL 散度退火计数器
#         # ==========================================
#         self.register_buffer('step_counter', torch.tensor(0))
#         self.beta_max = 0.005  # 限制 KL 散度的最大权重，防止特征均值化坍塌
#         self.anneal_steps = 5000.0  # 前 5000 次 iteration 缓慢增加 KL 约束
#
#     def forward(self, part_features, visibility, global_features_cond=None, memory_features_cond=None,
#                 teacher_target=None):
#         N, K, D = part_features.size()
#         original_dtype = part_features.dtype
#         weight_dtype = next(self.encoder.parameters()).dtype
#
#         # --- 准备输入 ---
#         detached_features = part_features.detach().to(weight_dtype)
#         vis_mask = visibility.unsqueeze(-1).to(weight_dtype)
#         mask_tokens = self.mask_token.to(weight_dtype).expand(N, K, D)
#
#         input_tokens = detached_features * vis_mask + mask_tokens * (1 - vis_mask)
#
#         # 动态拼接 Prompts
#         offset = 0
#         prompt_list = []
#         if memory_features_cond is not None:
#             prompt_list.append(memory_features_cond.unsqueeze(1).detach().to(weight_dtype))
#             offset += 1
#         if global_features_cond is not None:
#             prompt_list.append(global_features_cond.unsqueeze(1).detach().to(weight_dtype))
#             offset += 1
#
#         if len(prompt_list) > 0:
#             input_tokens = torch.cat(prompt_list + [input_tokens], dim=1)
#
#         # ==========================================
#         # 🚀 强行关闭 AMP 避开 PyTorch 底层 Bug
#         # ==========================================
#         with torch.cuda.amp.autocast(enabled=False):
#             # 1. 编码 (Encoder)
#             enc_out = self.encoder(input_tokens)
#             enc_parts = enc_out[:, offset:, :]  # 取回 K 个局部特征
#
#             # 2. 潜空间映射 (Bottleneck)
#             mu = self.fc_mu(enc_parts)
#             logvar = self.fc_logvar(enc_parts)
#
#             # 限制 logvar 防止数值爆炸 (绝对的安全防线)
#             logvar = torch.clamp(logvar, min=-15.0, max=15.0)
#
#             # 重参数化采样 (Reparameterization Trick)
#             if self.training:
#                 std = torch.exp(0.5 * logvar)
#                 eps = torch.randn_like(std)
#                 z = mu + eps * std
#             else:
#                 z = mu  # 测试时使用确定性的均值
#
#             # 3. 解码 (Decoder)
#             dec_in = self.fc_dec(z)
#             dec_out = self.decoder(dec_in)  # 再过一层 Attention 融合上下文
#
#         compensated_features = dec_out.to(original_dtype)
#
#         # ==========================================
#         # 🚀 损失计算体系 (重构 Loss + KL 散度)
#         # ==========================================
#         total_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#         dummy_kl = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#
#         if self.training:
#             # --- A. KL 散度约束 (要求潜变量服从标准高斯分布) ---
#             # Formula: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
#             kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1)
#             kl_loss = kl_loss.mean()
#
#             # 动态计算当前步的 Beta 权重 (KL 退火)
#             current_step = self.step_counter.item()
#             beta = self.beta_max * min(1.0, current_step / self.anneal_steps)
#             if self.training:
#                 self.step_counter += 1
#
#             # --- B. InfoNCE 重构损失 ---
#             vis_bool = visibility > 0.5
#             recon_loss = torch.tensor(0.0, device=part_features.device, dtype=original_dtype)
#
#             # if vis_bool.any():
#             #     comp_feat = compensated_features[vis_bool]
#             #
#             #     # 🌟 统一靶点开关的作用点
#             #     if teacher_target is not None:
#             #         real_feat = teacher_target[vis_bool].detach()
#             #     else:
#             #         real_feat = part_features.detach()[vis_bool]
#             #
#             #     comp_feat_norm = nn.functional.normalize(comp_feat, p=2, dim=-1)
#             #     real_feat_norm = nn.functional.normalize(real_feat, p=2, dim=-1)
#             #
#             #     logits = torch.matmul(comp_feat_norm, real_feat_norm.t()) / self.tau
#             #     labels = torch.arange(comp_feat_norm.size(0), device=comp_feat.device)
#             #
#             #     recon_loss = nn.functional.cross_entropy(logits, labels).to(original_dtype)
#             if vis_bool.any():
#                 comp_feat = compensated_features[vis_bool]
#
#                 # 🌟 切换策略：使用“带结构的余弦对齐”而不是对比损失
#                 # 这种方法只关注“自身对齐”，完全不涉及负样本，天然避免了部位推开的坍塌
#                 if teacher_target is not None:
#                     real_feat = teacher_target[vis_bool].detach()
#                 else:
#                     real_feat = detached_features_orig[vis_bool]
#
#                 # 1. 归一化
#                 comp_feat_norm = nn.functional.normalize(comp_feat, p=2, dim=-1)
#                 real_feat_norm = nn.functional.normalize(real_feat, p=2, dim=-1)
#
#                 # 2. 纯粹的结构对齐：只计算正对 (即同一个部位的相似度)
#                 # 这完全避开了你担心的“语义推开”问题，因为它根本不计算不同部位之间的距离
#                 cos_sim = (comp_feat_norm * real_feat_norm).sum(dim=-1)
#                 recon_loss = (1.0 - cos_sim).mean()
#
#             # 🌟 内部直接融合：对外部透明
#             total_loss = recon_loss + beta * kl_loss
#
#         # 6. 门控融合输出
#         vis_mask_orig = visibility.unsqueeze(-1).to(original_dtype)
#         final_features = part_features.detach() * vis_mask_orig + compensated_features * (1 - vis_mask_orig)
#
#         # 返回第三个参数 total_loss，外部的 vae_recon_loss 会无缝接住它！
#         return final_features, dummy_kl, total_loss
import torch
import torch.nn as nn


class CrossGraphMatchingCompensator(nn.Module):
    # 🌟 恢复了 num_layers 参数
    def __init__(self, embed_dim=512, num_heads=8, num_layers=2, parts_num=8):
        super().__init__()
        self.parts_num = parts_num
        self.num_layers = num_layers

        # 🌟 创新点：多层跨图匹配堆叠 (Multi-layer Cross-Graph Matcher)
        self.matchers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1, batch_first=True)
            for _ in range(num_layers)
        ])

        # 多层网络必备：层归一化 (稳定梯度，防止多层特征尺度偏移)
        self.norms = nn.ModuleList([
            nn.LayerNorm(embed_dim) for _ in range(num_layers)
        ])

        # 遮挡占位符
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        # 动态自适应的 图匹配拓扑矩阵 [K, K]
        self.topo_mask = nn.Parameter(torch.zeros(parts_num, parts_num))
        self._initialize_topology()

    def _initialize_topology(self):
        """🌟 自适应拓扑规则分发器"""
        nn.init.constant_(self.topo_mask, float('-inf'))

        with torch.no_grad():
            # 同部位匹配 (对角线)
            for i in range(self.parts_num):
                self.topo_mask[i, i] = 0.0

            if self.parts_num == 8:
                # 【8 部件模式的解剖学连边】
                self._add_edge(2, 3)  # 左右臂
                self._add_edge(4, 5)  # 左右腿
                self._add_edge(6, 7)  # 左右鞋

                self._add_edge(1, 2);
                self._add_edge(1, 3)  # 躯干-手臂
                self._add_edge(1, 4);
                self._add_edge(1, 5)  # 躯干-大腿
                self._add_edge(4, 6);
                self._add_edge(5, 7)  # 腿-鞋

            elif self.parts_num == 5:
                # 【5 部件模式的解剖学连边】
                self._add_edge(3, 4)  # 左右鞋

                self._add_edge(0, 1)  # 头-上半身
                self._add_edge(1, 2)  # 上半身-下半身
                self._add_edge(2, 3);
                self._add_edge(2, 4)  # 下半身-鞋子

            else:
                # 【兜底模式】
                for i in range(self.parts_num - 1):
                    self._add_edge(i, i + 1)

    def _add_edge(self, idx1, idx2):
        self.topo_mask[idx1, idx2] = 0.0
        self.topo_mask[idx2, idx1] = 0.0

    def forward(self, part_features, visibility, memory_part_features, text_features=None):
        N, K, D = part_features.size()
        weight_dtype = next(self.matchers[0].parameters()).dtype
        original_dtype = part_features.dtype

        # 准备 Graph A 和 Graph B
        vis_mask = visibility.unsqueeze(-1).to(weight_dtype)
        mask_tokens = self.mask_token.to(weight_dtype).expand(N, K, D)

        instance_nodes = part_features.detach().to(weight_dtype) * vis_mask + mask_tokens * (1 - vis_mask)
        memory_nodes = memory_part_features.detach().to(weight_dtype)

        # 文本 Prompt 调制
        if text_features is not None:
            # text_cond = text_features.unsqueeze(1).to(weight_dtype)

            # ========== 🌟 修复：去掉 .unsqueeze(1) ==========
            # 因为 text_features 已经是完美的 [N, K, D]
            # 直接转换精度后，与 [N, K, D] 的 instance_nodes 进行点对点相加！
            text_cond = text_features.to(weight_dtype)
            instance_nodes = instance_nodes + text_cond

        # 🌟 执行多层拓扑感知跨图匹配
        with torch.cuda.amp.autocast(enabled=False):
            curr_query = instance_nodes

            for i in range(self.num_layers):
                # 每一层都带着不断进化的 curr_query 去记忆库中精细匹配
                matched_out, _ = self.matchers[i](
                    query=curr_query,
                    key=memory_nodes,
                    value=memory_nodes,
                    attn_mask=self.topo_mask
                )
                # 经典的 Transformer 残差融合 + 归一化
                curr_query = self.norms[i](curr_query + matched_out)

            matched_features = curr_query

        matched_features = matched_features.to(original_dtype)

        # 门控融合
        vis_mask_orig = visibility.unsqueeze(-1).to(original_dtype)
        final_features = part_features.detach() * vis_mask_orig + matched_features * (1 - vis_mask_orig)

        return final_features, matched_features



# class ProxyTransformerDecoderLayer(nn.Module):
#
#     def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
#                  activation="relu", normalize_before=False):
#         super().__init__()
#         self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
#         self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
#         # Implementation of Feedforward model
#         self.linear1 = nn.Linear(d_model, dim_feedforward)
#         self.dropout = nn.Dropout(dropout)
#         self.linear2 = nn.Linear(dim_feedforward, d_model)
#
#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm1 = self.norm1.requires_grad_()
#         self.norm2 = nn.LayerNorm(d_model)
#         # self.norm2 = self.norm2.requires_grad_()
#         self.norm3 = nn.LayerNorm(d_model)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.dropout3 = nn.Dropout(dropout)
#
#         self.activation = _get_activation_fn(activation)
#         self.normalize_before = normalize_before
#
#     def with_pos_embed(self, tensor, pos):
#         return tensor if pos is None else tensor + pos
#
#     def forward_post(self, prototype, global_feat,
#                      pos, query_pos):
#         q = k = self.with_pos_embed(prototype, query_pos)
#         prototype_2 = self.self_attn(q, k, value=prototype)[0]
#         prototype = prototype + self.dropout1(prototype_2)
#         prototype = self.norm1(prototype)
#         # [修改点 1] 开启 need_weights=True，并接收返回的权重
#         # multihead_attn 返回 (output, attn_weights)
#         # attn_weights shape: [bs, num_query, seq_len] (即 [bs, 17, 129])
#         # out_prototype = self.multihead_attn(query=self.with_pos_embed(prototype, query_pos),
#         #                            key=self.with_pos_embed(global_feat, pos),
#         #                            value=global_feat)[0]
#         out_prototype,attn_weights = self.multihead_attn(query=self.with_pos_embed(prototype, query_pos),
#                                             key=self.with_pos_embed(global_feat, pos),
#                                             value=global_feat,need_weights=True)# 必须显式开启
#         prototype = prototype + self.dropout2(out_prototype)
#         prototype = self.norm2(prototype)
#         prototype = self.linear2(self.dropout(self.activation(self.linear1(prototype))))
#         prototype = prototype + self.dropout3(prototype)
#         prototype = self.norm3(prototype)
#         # return prototype
#         # [修改点 2] 返回特征的同时，也返回注意力权重
#         return prototype, attn_weights
#     def forward(self, prototype, global_feat, pos=None, query_pos=None):
#         return self.forward_post(prototype, global_feat, pos, query_pos)
# def _get_clones(module, N):
#     return nn.ModuleList([copy.deepcopy(module) for i in range(N)])
# def _get_activation_fn(activation):
#     """Return an activation function given a string"""
#     if activation == "relu":
#         return F.relu
#     if activation == "gelu":
#         return F.gelu
#     if activation == "glu":
#         return F.glu
#     raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
# class ProxyTransformerDecoder(nn.Module):
#
#     def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
#         super().__init__()
#         self.layers = _get_clones(decoder_layer, num_layers)
#         self.num_layers = num_layers
#         self.norm = norm
#         self.return_intermediate = return_intermediate
#
#     def forward(self, prototype, global_feat,
#                 pos = None, query_pos = None):
#         output = prototype
#         intermediate = []
#         last_attn_weights = None  # 用于存储最后一层的注意力
#         for layer in self.layers:
#             # output = layer(output, global_feat,
#             #                pos=pos, query_pos=query_pos)
#             output,last_attn_weights = layer(output, global_feat,
#                            pos=pos, query_pos=query_pos)
#             if self.return_intermediate:
#                 intermediate.append(self.norm(output))
#         if self.norm is not None:
#             output = self.norm(output)
#             if self.return_intermediate:
#                 intermediate.pop()
#                 intermediate.append(output)
#         if self.return_intermediate:
#             return torch.stack(intermediate)
#         # return output
#         # [修改点 3] 返回 Output 和 最后一层的 Attention Weights
#         return output, last_attn_weights


import copy


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


# ==========================================================
# 🚀 隐式拓扑代理模块专属类 (严格匹配 PyTorch 维度标准)
# ==========================================================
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
            nn.Linear(dim_feedforward, d_model)
        )

    def forward(self, tgt, memory, query_pos=None):
        # tgt/query_pos 维度: [K, N, C]
        # memory 维度: [L, N, C]
        q = k = v = self.norm1(tgt)
        if query_pos is not None:
            q = q + query_pos
            k = k + query_pos
        tgt2 = self.self_attn(q, k, v)[0]
        tgt = tgt + self.dropout(tgt2)

        tgt2 = self.norm2(tgt)
        if query_pos is not None:
            tgt2 = tgt2 + query_pos

        # 交叉注意力：在此抓取视觉特征，并返回注意力权重
        # attn_weights 维度自动匹配为: [N, K, L]
        tgt3, attn_weights = self.multihead_attn(query=tgt2, key=memory, value=memory)
        tgt = tgt + self.dropout(tgt3)

        tgt2 = self.norm3(tgt)
        tgt2 = self.mlp(tgt2)
        tgt = tgt + self.dropout(tgt2)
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
