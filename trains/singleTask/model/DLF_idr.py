"""
IDR V6: Interact-Decompose-Fuse 架构 (逐模态监督)
==================================================
V5→V6关键改进:
1. 逐模态特有预测: 每个s流独立预测头(logits_l/v/a) → 直接梯度信号防衰减
2. Modality Dropout: 训练时随机丢弃音频/视觉 → 增强跨模态鲁棒性
3. SWA起始E5→E10: 排除最差早期epoch

数据流:
L1  特征提取            BERT + Conv1d投影
L2  语言引导交互         l-self + v←l + a←l + 共享FFN
  [Modality Dropout]    随机丢弃A/V (仅训练)
L3  残差分解            SharedExtractor→c, s=h-gate⊙c
L5  门控融合            标量门控+逐模态预测+MLP
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from ...subNets import BertTextEncoder
from .idr_modules import (
    LanguageGuidedInteraction,
    ResidualDecomposition,
    IterativeRefinement,
    GatedFusion,
    orth_regularization,
)


class DLF_IDR(nn.Module):
    def __init__(self, args):
        super(DLF_IDR, self).__init__()
        if args.use_bert:
            self.text_model = BertTextEncoder(
                use_finetune=args.use_finetune,
                transformers=args.transformers,
                pretrained=args.pretrained,
            )
        self.use_bert = args.use_bert
        dst_feature_dims, nheads = args.dst_feature_dim_nheads

        # 数据集参数
        if args.dataset_name == 'mosi':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 375
        if args.dataset_name == 'mosei':
            if args.need_data_aligned:
                self.len_l, self.len_v, self.len_a = 50, 50, 50
            else:
                self.len_l, self.len_v, self.len_a = 50, 500, 500

        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l = self.d_a = self.d_v = dst_feature_dims
        self.num_heads = nheads
        self.text_dropout = args.text_dropout
        self.output_dropout = args.output_dropout
        attn_dropout = args.attn_dropout

        # ========== L1: 特征提取层 ==========
        self.proj_l = nn.Conv1d(
            self.orig_d_l, self.d_l,
            kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False
        )
        self.proj_a = nn.Conv1d(
            self.orig_d_a, self.d_a,
            kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False
        )
        self.proj_v = nn.Conv1d(
            self.orig_d_v, self.d_v,
            kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False
        )

        # ========== L2: 语言引导跨模态交互 (V5 B2) ==========
        num_interaction_layers = getattr(args, 'idr_num_interaction_layers', 1)
        self.cross_modal_interaction = LanguageGuidedInteraction(
            embed_dim=self.d_l, num_heads=nheads,
            dropout=attn_dropout, num_layers=num_interaction_layers
        )

        # ========== L3: 残差分解层 (V5 B1: 标量gate) ==========
        gate_init = getattr(args, 'idr_gate_bias', -1.0)
        self.residual_decomposition = ResidualDecomposition(
            embed_dim=self.d_l, num_heads=nheads,
            dropout=attn_dropout, gate_init=gate_init
        )

        # ========== L4: 迭代精炼层 (V3: 默认禁用) ==========
        num_refine_iters = getattr(args, 'idr_num_refine_iters', 0)
        self.iterative_refinement = IterativeRefinement(
            embed_dim=self.d_l, num_heads=nheads,
            dropout=attn_dropout, num_iters=num_refine_iters
        )

        # ========== L5: 门控融合 (V5 B3) ==========
        fusion_dropout = getattr(args, 'output_dropout', 0.5)
        self.attention_fusion = GatedFusion(
            embed_dim=self.d_l, output_dim=1, dropout=fusion_dropout
        )

        # ========== 正交正则权重 ==========
        self.orth_weight = getattr(args, 'idr_orth_weight', 0.1)

        # ========== V6: Modality Dropout (增强跨模态鲁棒性) ==========
        self.modality_dropout = getattr(args, 'idr_modality_dropout', 0.1)

        # ========== Mixup (V3: broken Mixup, 对抗训练式正则) ==========
        self.mixup_alpha = getattr(args, 'idr_mixup_alpha', 0.2)

    def _feature_mixup(self, h_l, h_v, h_a):
        """
        V3: Broken Mixup (对抗训练式正则)
        
        只混合特征, 不混合标签。等价于对抗训练:
        模型必须从被扰动的输入中预测正确标签。
        实验证明比标准Mixup提供更强正则, 泛化更好。
        
        注意: 训练指标会系统性偏低(混合预测 vs 原始标签),
        但这是正常的, eval时Mixup关闭, 指标正确。
        """
        if not self.training or self.mixup_alpha <= 0:
            return h_l, h_v, h_a
        
        B = h_l.size(1)
        lam = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample((B,))
        lam = lam.to(h_l.device)
        perm = torch.randperm(B, device=h_l.device)
        
        # 对每路特征做mixup: h = λ·h + (1-λ)·h[perm]
        lam_feat = lam.view(1, B, 1)  # [1, B, 1] for broadcasting
        h_l = lam_feat * h_l + (1 - lam_feat) * h_l[:, perm, :]
        h_v = lam_feat * h_v + (1 - lam_feat) * h_v[:, perm, :]
        h_a = lam_feat * h_a + (1 - lam_feat) * h_a[:, perm, :]
        
        return h_l, h_v, h_a

    def forward(self, text, audio, video):
        """
        IDR V5前向传播 (4层, L4默认跳过)
        输入: text[B,50,768] audio[B,50,5] video[B,50,20]
        输出: 字典 (与训练循环兼容)
        """
        # ========== L1: 特征提取 ==========
        if self.use_bert:
            text = self.text_model(text)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)

        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        # [B, D, S] → [S, B, D]
        h_l = proj_x_l.permute(2, 0, 1)
        h_v = proj_x_v.permute(2, 0, 1)
        h_a = proj_x_a.permute(2, 0, 1)

        # ========== L2: 语言引导交互 ==========
        h_l, h_v, h_a = self.cross_modal_interaction(h_l, h_v, h_a)

        # V6: Modality Dropout — 训练时随机丢弃A/V, 增强跨模态鲁棒性
        if self.training and self.modality_dropout > 0:
            if torch.rand(1).item() < self.modality_dropout:
                h_v = torch.zeros_like(h_v)
            if torch.rand(1).item() < self.modality_dropout:
                h_a = torch.zeros_like(h_a)

        # Mixup正则 (在L2输出上, L3分解之前)
        h_l, h_v, h_a = self._feature_mixup(h_l, h_v, h_a)

        # ========== L3: 残差分解 (标量gate, 无LayerNorm) ==========
        s_l, s_v, s_a, c, decompose_gate_info, recon_loss = self.residual_decomposition(h_l, h_v, h_a)

        # ========== L4: 迭代精炼 (默认跳过) ==========
        if self.iterative_refinement.num_iters > 0:
            s_l, s_v, s_a, c, refine_gate_info = self.iterative_refinement(s_l, s_v, s_a, c)
        else:
            refine_gate_info = {}

        # ========== L5: 门控融合 (V6: 逐模态预测) ==========
        output_logit, logits_c, logits_s, logits_l, logits_v, logits_a = self.attention_fusion(s_l, s_v, s_a, c)

        # ========== 正交正则 (V3: |cos|替代cos²) ==========
        orth_loss = orth_regularization(s_l, s_v, s_a, c)

        # ========== 输出字典 ==========
        gate_info = {}
        gate_info.update(decompose_gate_info)
        gate_info.update(refine_gate_info)

        res = {
            'output_logit': output_logit,
            'logits_c': logits_c,
            'logits_s': logits_s,
            'logits_l': logits_l,
            'logits_v': logits_v,
            'logits_a': logits_a,
            'orth_loss': orth_loss,
            'recon_loss': recon_loss,
            's_l': s_l, 's_v': s_v, 's_a': s_a, 'c': c,
            'h_l': h_l, 'h_v': h_v, 'h_a': h_a,
            'origin_l': proj_x_l.permute(2, 0, 1),
            'origin_v': proj_x_v.permute(2, 0, 1),
            'origin_a': proj_x_a.permute(2, 0, 1),
            'gate_info': gate_info,
        }
        return res
