"""
LCEF: Language-Centric Enhancement Fusion
==========================================
完全替代 IDR V6 的残差分解范式。

核心理念 (来自知识库):
- DLF 非对称语言中心解耦: 以文本为锚点, A/V 分离 Relevant/Irrelevant
- CMGA Forget Gate: 过滤跨模态交互中的无效信息 (~28%)
- 语言是情感分析的主导模态 — 应用于 L2 交互 + L4 增强

5层数据流:
L1  特征提取              BERT + Conv1d 投影
L2  语言引导交互           l-self + v←l(ForgetGate) + a←l(ForgetGate) + 共享FFN
    [Modality Dropout]    随机丢弃 A/V (p=0.25, 知识库推荐最优值)
L3  特征解耦 (FDM)        投影分离 Relevant(语言相关) + Irrelevant(无关, 丢弃)
L4  语言中心增强           文本自增强 + V/A 被语言引导增强
L5  门控融合               标量门控信息交换 + MLP 预测 + 辅助logits

损失: 2.0*L_main + 0.3*L_aux + orth*L_disen_orth + recon*L_disen_recon
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from ...subNets import BertTextEncoder
from .idr_modules import (
    LanguageGuidedInteraction,
    FeatureDisentanglement,
    LanguageCentricEnhancement,
    CrossAttentionFusion,
    disen_orth_loss,
    disen_recon_loss,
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

        # ========== L1: 特征提取层 (保留) ==========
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

        # ========== L2: 语言引导交互 + CMGA Forget Gate ==========
        num_interaction_layers = getattr(args, 'idr_num_interaction_layers', 1)
        forget_gate_bias = getattr(args, 'idr_forget_gate_bias', 1.0)
        self.cross_modal_interaction = LanguageGuidedInteraction(
            embed_dim=self.d_l, num_heads=nheads,
            dropout=attn_dropout, num_layers=num_interaction_layers,
            forget_gate_bias=forget_gate_bias,
        )

        # ========== L3: 特征解耦 FDM (DLF-style) ==========
        self.feature_disentanglement = FeatureDisentanglement(
            embed_dim=self.d_l
        )

        # ========== L4: 语言中心增强 (替代 IterativeRefinement) ==========
        num_enhance_layers = getattr(args, 'idr_num_interaction_layers', 1)
        self.language_centric_enhancement = LanguageCentricEnhancement(
            embed_dim=self.d_l, num_heads=nheads,
            dropout=attn_dropout, forget_gate_bias=forget_gate_bias,
            num_layers=num_enhance_layers,
        )

        # ========== L5: 跨注意力融合 (CrossAttentionFusion v2) ==========
        fusion_dropout = getattr(args, 'output_dropout', 0.5)
        self.gated_fusion = CrossAttentionFusion(
            embed_dim=self.d_l, output_dim=1, dropout=fusion_dropout,
            num_heads=nheads, attn_dropout=attn_dropout,
        )

        # ========== 解耦约束权重 ==========
        self.orth_weight = getattr(args, 'idr_orth_weight', 0.1)
        self.recon_weight = getattr(args, 'idr_recon_weight', 0.3)

        # ========== Modality Dropout (降低至0.15, Run1的0.25导致训练噪声过大) ==========
        self.modality_dropout = getattr(args, 'idr_modality_dropout', 0.15)

        # ========== Broken Mixup (α=0.1, 降低混合强度以改善训练拟合) ==========
        self.mixup_alpha = getattr(args, 'idr_mixup_alpha', 0.1)

    def _feature_mixup(self, h_l, h_v, h_a):
        """
        Broken Mixup: 只混合特征不混合标签 (等价对抗训练)

        V3/V5/V6 验证: 比标准 Mixup 提供更强正则,
        是 MOSI 小数据集的最佳正则化手段。
        训练指标会系统性偏低, eval 时关闭, 指标正确。
        """
        if not self.training or self.mixup_alpha <= 0:
            return h_l, h_v, h_a

        B = h_l.size(1)
        lam = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample((B,))
        lam = lam.to(h_l.device)
        perm = torch.randperm(B, device=h_l.device)

        lam_feat = lam.view(1, B, 1)
        h_l = lam_feat * h_l + (1 - lam_feat) * h_l[:, perm, :]
        h_v = lam_feat * h_v + (1 - lam_feat) * h_v[:, perm, :]
        h_a = lam_feat * h_a + (1 - lam_feat) * h_a[:, perm, :]

        return h_l, h_v, h_a

    def forward(self, text, audio, video):
        """
        LCEF 前向传播

        输入: text[B,50,768] audio[B,50,5] video[B,50,20]
        输出: 字典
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

        h_l = proj_x_l.permute(2, 0, 1)  # [S, B, D]
        h_v = proj_x_v.permute(2, 0, 1)
        h_a = proj_x_a.permute(2, 0, 1)

        # ========== L2: 语言引导交互 + Forget Gate ==========
        h_l, h_v, h_a = self.cross_modal_interaction(h_l, h_v, h_a)

        # Modality Dropout (知识库推荐 p=0.25)
        if self.training and self.modality_dropout > 0:
            if torch.rand(1).item() < self.modality_dropout:
                h_v = torch.zeros_like(h_v)
            if torch.rand(1).item() < self.modality_dropout:
                h_a = torch.zeros_like(h_a)

        # Broken Mixup (V3 验证最优的正则)
        h_l, h_v, h_a = self._feature_mixup(h_l, h_v, h_a)

        # ========== L3: 特征解耦 (DLF-style Relevant/Irrelevant) ==========
        (rel_l, rel_v, rel_a), (irr_l, irr_v, irr_a) = \
            self.feature_disentanglement(h_l, h_v, h_a)

        # ========== L4: 语言中心增强 ==========
        rel_l, rel_v, rel_a = self.language_centric_enhancement(rel_l, rel_v, rel_a)

        # ========== L5: 门控融合预测 ==========
        output_logit, logits_aux, s_l_p, s_v_p, s_a_p, s_c_p = \
            self.gated_fusion(rel_l, rel_v, rel_a)

        # ========== 解耦约束 ==========
        orth_loss = disen_orth_loss(rel_l, rel_v, rel_a, irr_l, irr_v, irr_a)
        recon_loss = disen_recon_loss(h_l, h_v, h_a, rel_l, rel_v, rel_a,
                                       irr_l, irr_v, irr_a)

        # ========== 输出字典 (兼容训练循环) ==========
        res = {
            'output_logit': output_logit,
            'logits_c': logits_aux,          # 辅助预测 (替代 c_aux)
            'logits_s': logits_aux,          # 辅助预测 (替代 s_aux, 共享同一输出)
            'orth_loss': orth_loss,          # 解耦正交损失 (兼容旧 key)
            'recon_loss': recon_loss,        # 解耦重构损失 (兼容旧 key)
            # 特征诊断: 兼容旧 key 名, 映射为新特征
            's_l': rel_l, 's_v': rel_v, 's_a': rel_a,  # rel → s (兼容)
            'c': irr_l,                      # irr_l 给 c 占位 (兼容)
            'h_l': h_l, 'h_v': h_v, 'h_a': h_a,
            'origin_l': proj_x_l.permute(2, 0, 1),
            'origin_v': proj_x_v.permute(2, 0, 1),
            'origin_a': proj_x_a.permute(2, 0, 1),
            # 新诊断 key (供新型日志使用)
            'rel_l': rel_l, 'rel_v': rel_v, 'rel_a': rel_a,
            'irr_l': irr_l, 'irr_v': irr_v, 'irr_a': irr_a,
            'gate_info': {},                 # 无旧gate, 空dict兼容
        }
        return res
