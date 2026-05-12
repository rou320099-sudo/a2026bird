"""
IDR: Interact-Decompose-Refine 架构
====================================
5层数据流, 每个模块都被后续模块直接消费, 没有只算损失的死胡同:

L1  特征提取            BERT + Conv1d投影
L2  跨模态交互          3模态全交叉注意力 (替代6个独立编码器)
L3  残差分解            SharedExtractor→c, s=h-gate⊙c (替代VICReg+重构+OT)
L4  迭代精炼            语言引导+c增强+重新分解 (替代L5精炼+L7增强)
L5  融合+预测           注意力加权融合+辅助预测 (替代QualityGateFusion+8个预测头)

关键设计:
1. 先交互后分解 — 交互后的表示比原始表示更好地定义"共享"和"特有"
2. 结构性正交 — s = h - gate⊙c 保证s⊥c, 不依赖VICReg
3. 精炼后重新分解 — 确保增强后s/c仍保持分离
4. 每个中间表示都流入下一模块 — 没有只算损失不回流的死胡同
5. 注意力池化融合 — 保留序列级信息, 比只取最后时间步更充分

参数: ~0.8M (当前CMDA-Net ~2.0M, 减少60%)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from ...subNets import BertTextEncoder
from .idr_modules import (
    CrossModalInteraction,
    ResidualDecomposition,
    IterativeRefinement,
    AttentionFusion,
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

        # ========== L2: 跨模态交互层 (2层堆叠) ==========
        num_interaction_layers = getattr(args, 'idr_num_interaction_layers', 2)
        self.cross_modal_interaction = CrossModalInteraction(
            embed_dim=self.d_l, num_heads=nheads,
            dropout=attn_dropout, num_layers=num_interaction_layers
        )

        # ========== L3: 残差分解层 ==========
        self.residual_decomposition = ResidualDecomposition(
            embed_dim=self.d_l, num_heads=nheads, dropout=attn_dropout
        )

        # ========== L4: 迭代精炼层 ==========
        num_refine_iters = getattr(args, 'idr_num_refine_iters', 1)
        self.iterative_refinement = IterativeRefinement(
            embed_dim=self.d_l, num_heads=nheads,
            dropout=attn_dropout, num_iters=num_refine_iters
        )

        # ========== L5: 融合+预测 (注意力加权) ==========
        fusion_dropout = getattr(args, 'output_dropout', 0.3)
        self.attention_fusion = AttentionFusion(
            embed_dim=self.d_l, output_dim=1, dropout=fusion_dropout
        )

        # ========== 正交正则权重 ==========
        self.orth_weight = getattr(args, 'idr_orth_weight', 0.05)

    def forward(self, text, audio, video):
        """
        IDR前向传播 (5层)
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

        # ========== L2: 跨模态交互 ==========
        h_l, h_v, h_a = self.cross_modal_interaction(h_l, h_v, h_a)

        # ========== L3: 残差分解 ==========
        s_l, s_v, s_a, c, decompose_gate_info = self.residual_decomposition(h_l, h_v, h_a)

        # ========== L4: 迭代精炼 ==========
        s_l, s_v, s_a, c, refine_gate_info = self.iterative_refinement(s_l, s_v, s_a, c)

        # ========== L5: 融合+预测 ==========
        output_logit, logits_c, logits_s = self.attention_fusion(s_l, s_v, s_a, c)

        # ========== 正交正则 (轻量) ==========
        orth_loss = orth_regularization(s_l, s_v, s_a, c)

        # ========== 输出字典 (与训练循环兼容) ==========
        # 合并所有gate信息用于监控
        gate_info = {}
        gate_info.update(decompose_gate_info)
        gate_info.update(refine_gate_info)

        res = {
            # 主预测
            'output_logit': output_logit,
            # 辅助预测
            'logits_c': logits_c,
            'logits_s': logits_s,
            # 正交正则损失
            'orth_loss': orth_loss,
            # 特征 (用于监控/可视化)
            's_l': s_l,
            's_v': s_v,
            's_a': s_a,
            'c': c,
            # 交互后特征 (用于诊断)
            'h_l': h_l,
            'h_v': h_v,
            'h_a': h_a,
            # 原始特征
            'origin_l': proj_x_l.permute(2, 0, 1),
            'origin_v': proj_x_v.permute(2, 0, 1),
            'origin_a': proj_x_a.permute(2, 0, 1),
            # gate诊断信息
            'gate_info': gate_info,
        }
        return res
