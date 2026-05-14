"""
IDR V5 Modules: Interact-Decompose-Fuse 架构核心模块
====================================================
V3→V5关键改进 (方案B):
1. B1: 标量Gate (3个Parameter替代15K参数) + 去掉s的LayerNorm
   - 保留恒等性 gate·c + s ≈ h, 消除recon_loss需求
   - Gate梯度路径: task_loss → s → gate*c → gate_raw (直接, 无LayerNorm稀释)
2. B2: 语言引导交互 (l-self + v←l + a←l) + 共享FFN
   - 替代全交叉注意力, 提供"语言主导情感"的归纳偏置
   - 3个独立FFN合并为1个共享FFN, 减少参数
3. B3: 门控融合替代交叉注意力融合
   - 4个MHA → 4个标量门控, 参数从71K降至~31K

模块列表:
1. LanguageGuidedInteraction  - 语言引导跨模态交互 (V5新增, B2)
2. ResidualDecomposition       - 残差分解 (V5: 标量gate+无LayerNorm, B1)
3. GatedCrossAttention         - 门控跨模态注意力 (保持不变)
4. IterativeRefinement         - 迭代精炼 (保持不变)
5. GatedFusion                 - 门控融合预测 (V5新增, B3)
6. orth_regularization         - 正交正则 (保持不变)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Language-Guided Interaction Layer (V5: B2)
# ============================================================

class LanguageGuidedInteraction(nn.Module):
    """
    V5 B2: 语言引导跨模态交互

    替代V3的全交叉注意力(cat→self-attention→split):
    - l: self-attention 语言自精炼
    - v←l: cross-attention 视觉从语言获取语义上下文
    - a←l: cross-attention 音频从语言获取语义上下文
    - 共享FFN: 3模态共用1个FFN, 减少参数+增强泛化

    归纳偏置: 语言是情感分析的主导模态, 非语言模态需要语言引导
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            LanguageGuidedInteractionLayer(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, h_l, h_v, h_a):
        """
        输入: h_l, h_v, h_a [S, B, D] (来自Conv1d投影)
        输出: h_l', h_v', h_a' [S, B, D] (交互后的表示)
        """
        for layer in self.layers:
            h_l, h_v, h_a = layer(h_l, h_v, h_a)
        return h_l, h_v, h_a


class LanguageGuidedInteractionLayer(nn.Module):
    """单层语言引导交互"""
    def __init__(self, embed_dim, num_heads=10, dropout=0.1):
        super().__init__()
        # 语言自注意力
        self.l_self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.l_self_norm = nn.LayerNorm(embed_dim)

        # 视觉 ← 语言 交叉注意力
        self.v_cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.v_cross_norm = nn.LayerNorm(embed_dim)

        # 音频 ← 语言 交叉注意力
        self.a_cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.a_cross_norm = nn.LayerNorm(embed_dim)

        # 共享FFN (V5: 3模态共用, 减少~20K参数)
        self.shared_ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm_l = nn.LayerNorm(embed_dim)
        self.ffn_norm_v = nn.LayerNorm(embed_dim)
        self.ffn_norm_a = nn.LayerNorm(embed_dim)

    def forward(self, h_l, h_v, h_a):
        # 1. 语言自注意力: 语言精炼自身表示
        l_attn, _ = self.l_self_attn(h_l, h_l, h_l)
        h_l = self.l_self_norm(h_l + l_attn)

        # 2. 视觉 ← 语言: 视觉从语言获取语义上下文
        v_attn, _ = self.v_cross_attn(h_v, h_l, h_l)
        h_v = self.v_cross_norm(h_v + v_attn)

        # 3. 音频 ← 语言: 音频从语言获取语义上下文
        a_attn, _ = self.a_cross_attn(h_a, h_l, h_l)
        h_a = self.a_cross_norm(h_a + a_attn)

        # 4. 共享FFN: 所有模态通过同一个FFN
        h_l = self.ffn_norm_l(h_l + self.shared_ffn(h_l))
        h_v = self.ffn_norm_v(h_v + self.shared_ffn(h_v))
        h_a = self.ffn_norm_a(h_a + self.shared_ffn(h_a))

        return h_l, h_v, h_a


# ============================================================
# 2. Residual Decomposition Layer (V5: B1)
# ============================================================

class ResidualDecomposition(nn.Module):
    """
    V5 B1: 标量Gate + 无LayerNorm残差分解

    V3→V5关键修改:
    1. Gate: 逐元素Linear(D,D)×6 (15K参数) → 3个可学习标量 (3参数)
       - gate_raw_m (初始=-1.0, sigmoid≈0.27) → 直接可微
       - 梯度路径: task_loss → s → gate*c → sigmoid(gate_raw) 无中间层稀释
    2. 去掉s的LayerNorm: 保留 gate·c + s = h 的恒等性
       - V3问题: LayerNorm(h - gate*c)破坏了恒等式, 需要recon_loss补偿
       - V5: s = h - gate*c 直接输出, 恒等式天然成立, recon_loss=0
    3. gate每模态独立标量: 允许不同模态有不同的共享/特有平衡
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, gate_init=-1.0):
        super().__init__()
        self.embed_dim = embed_dim

        # 共享提取器 (保持不变)
        self.shared_query_proj = nn.Linear(embed_dim, embed_dim)
        self.shared_cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.shared_norm = nn.LayerNorm(embed_dim)
        self.shared_ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.shared_ffn_norm = nn.LayerNorm(embed_dim)

        # V5 B1: 标量gate (3个参数替代15K)
        # gate_init=-1.0 → sigmoid(-1.0)≈0.27, 初始偏向"特有"
        self.gate_raw_l = nn.Parameter(torch.tensor(gate_init))
        self.gate_raw_v = nn.Parameter(torch.tensor(gate_init))
        self.gate_raw_a = nn.Parameter(torch.tensor(gate_init))

    def forward(self, h_l, h_v, h_a):
        """
        输入: h_l, h_v, h_a [S, B, D] (交互后的表示)
        输出: s_l, s_v, s_a, c [S, B, D], gate_info dict, recon_loss (恒为0)
        """
        # Step A: 提取共享表示 (保持不变)
        shared_query = (h_l + h_v + h_a) / 3.0  # [S, B, D]
        shared_query = self.shared_query_proj(shared_query)

        kv = torch.cat([h_l, h_v, h_a], dim=0)  # [3S, B, D]

        c, _ = self.shared_cross_attn(shared_query, kv, kv)  # [S, B, D]
        c = self.shared_norm(shared_query + c)
        c = self.shared_ffn_norm(c + self.shared_ffn(c))

        # Step B: V5 标量gate分解
        gate_l = torch.sigmoid(self.gate_raw_l)  # scalar
        gate_v = torch.sigmoid(self.gate_raw_v)
        gate_a = torch.sigmoid(self.gate_raw_a)

        # s = h - gate·c  (无LayerNorm, 保留恒等性)
        s_l = h_l - gate_l * c
        s_v = h_v - gate_v * c
        s_a = h_a - gate_a * c

        # recon_loss恒为0 (恒等式天然成立, 无需约束)
        recon_loss = torch.tensor(0.0, device=h_l.device)

        gate_info = {
            'gate_l_mean': gate_l.detach(),
            'gate_v_mean': gate_v.detach(),
            'gate_a_mean': gate_a.detach(),
        }

        return s_l, s_v, s_a, c, gate_info, recon_loss


# ============================================================
# 3. Gated Cross Attention (for IterativeRefinement, 保持不变)
# ============================================================

class GatedCrossAttention(nn.Module):
    """
    门控跨模态注意力: 语言引导的跨模态信息聚合
    用于迭代精炼中s特征的语言引导增强

    优化点:
    - gate偏置初始化为0, 让增强从零开始渐进(不破坏s特征)
    - 残差连接保证信息不丢失
    """
    def __init__(self, embed_dim, num_heads=5, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.gate = nn.Linear(embed_dim * 2, embed_dim)
        nn.init.zeros_(self.gate.bias)
        self.gate_act = nn.Sigmoid()
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, query, key_value):
        """
        query: [S, B, D] (目标模态s_v或s_a)
        key_value: [S, B, D] (源模态s_l)
        返回: enhanced [S, B, D]
        """
        attn_out, _ = self.cross_attn(query, key_value, key_value)
        gate_input = torch.cat([query, attn_out], dim=-1)
        gate_val = self.gate_act(self.gate(gate_input))
        enhanced = self.norm(query + gate_val * attn_out)
        return enhanced


# ============================================================
# 4. Iterative Refinement Layer (保持不变)
# ============================================================

class IterativeRefinement(nn.Module):
    """
    迭代精炼: 支持 num_iters=0 禁用 (V3/V5: 默认禁用以减少过拟合)
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, num_iters=0):
        super().__init__()
        self.num_iters = num_iters

        for i in range(num_iters):
            setattr(self, f's2v_{i}', GatedCrossAttention(embed_dim, num_heads, dropout))
            setattr(self, f's2a_{i}', GatedCrossAttention(embed_dim, num_heads, dropout))
            setattr(self, f's_l_self_{i}', nn.MultiheadAttention(
                embed_dim, num_heads, dropout=dropout, batch_first=False
            ))
            setattr(self, f's_l_norm_{i}', nn.LayerNorm(embed_dim))
            setattr(self, f's_l_ffn_{i}', nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Dropout(dropout),
            ))
            setattr(self, f's_l_ffn_norm_{i}', nn.LayerNorm(embed_dim))

            setattr(self, f'c_self_{i}', nn.MultiheadAttention(
                embed_dim, num_heads, dropout=dropout, batch_first=False
            ))
            setattr(self, f'c_norm_{i}', nn.LayerNorm(embed_dim))
            setattr(self, f'c_ffn_{i}', nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Dropout(dropout),
            ))
            setattr(self, f'c_ffn_norm_{i}', nn.LayerNorm(embed_dim))

            for m_name in ['l', 'v', 'a']:
                gate = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.Sigmoid())
                nn.init.constant_(gate[0].bias, 0.5)
                setattr(self, f'rgate_{m_name}_{i}', gate)
                setattr(self, f'rnorm_s_{m_name}_{i}', nn.LayerNorm(embed_dim))
            setattr(self, f'rnorm_c_{i}', nn.LayerNorm(embed_dim))

            setattr(self, f'residual_alpha_{i}', nn.Parameter(torch.tensor(0.1)))

    def forward(self, s_l, s_v, s_a, c):
        gate_info = {}
        s_l_orig, s_v_orig, s_a_orig, c_orig = s_l, s_v, s_a, c

        for i in range(self.num_iters):
            s_v = getattr(self, f's2v_{i}')(s_v, s_l)
            s_a = getattr(self, f's2a_{i}')(s_a, s_l)
            s_l_attn, _ = getattr(self, f's_l_self_{i}')(s_l, s_l, s_l)
            s_l = getattr(self, f's_l_norm_{i}')(s_l + s_l_attn)
            s_l = getattr(self, f's_l_ffn_norm_{i}')(s_l + getattr(self, f's_l_ffn_{i}')(s_l))

            c_attn, _ = getattr(self, f'c_self_{i}')(c, c, c)
            c = getattr(self, f'c_norm_{i}')(c + c_attn)
            c = getattr(self, f'c_ffn_norm_{i}')(c + getattr(self, f'c_ffn_{i}')(c))

            for m_name, s_m in [('l', s_l), ('v', s_v), ('a', s_a)]:
                h_m = s_m + c
                gate = getattr(self, f'rgate_{m_name}_{i}')(torch.cat([h_m, c], dim=-1))
                s_new = getattr(self, f'rnorm_s_{m_name}_{i}')(h_m - gate * c)
                gate_info[f'refine_gate_{m_name}_{i}'] = gate.mean().detach()
                if m_name == 'l': s_l = s_new
                elif m_name == 'v': s_v = s_new
                else: s_a = s_new

            c = getattr(self, f'rnorm_c_{i}')(c)

            alpha = torch.sigmoid(getattr(self, f'residual_alpha_{i}'))
            s_l = s_l + alpha * s_l_orig
            s_v = s_v + alpha * s_v_orig
            s_a = s_a + alpha * s_a_orig
            c = c + alpha * c_orig

            gate_info[f'refine_residual_alpha_{i}'] = alpha.detach()

        return s_l, s_v, s_a, c, gate_info


# ============================================================
# 5. Gated Fusion + Prediction (V5: B3)
# ============================================================

class GatedFusion(nn.Module):
    """
    V6: 门控融合 + 逐模态特有预测

    相比V5 B3:
    - s↔c 门控信息交换 (保留)
    - concat + MLP → output (保留)
    - 新增: 每模态特有预测头 (logits_l/v/a) → 直接监督每个s流

    参数: ~35K (vs V5的31K, 增4K用于3个模态预测头)
    """
    def __init__(self, embed_dim, output_dim=1, dropout=0.5):
        super().__init__()
        self.embed_dim = embed_dim

        # 序列注意力池化
        self.attn_pool_l = nn.Linear(embed_dim, 1)
        self.attn_pool_v = nn.Linear(embed_dim, 1)
        self.attn_pool_a = nn.Linear(embed_dim, 1)
        self.attn_pool_c = nn.Linear(embed_dim, 1)

        # 标量门控
        self.gate_s_l = nn.Linear(embed_dim * 2, 1)
        self.gate_s_v = nn.Linear(embed_dim * 2, 1)
        self.gate_s_a = nn.Linear(embed_dim * 2, 1)
        self.gate_c = nn.Linear(embed_dim * 2, 1)

        # 最终预测 MLP
        self.proj = nn.Linear(embed_dim * 4, embed_dim * 2)
        self.out = nn.Linear(embed_dim * 2, output_dim)
        self.norm = nn.LayerNorm(embed_dim * 2)
        self.dropout = dropout

        # c辅助预测
        self.c_proj = nn.Linear(embed_dim, embed_dim)
        self.c_out = nn.Linear(embed_dim, output_dim)

        # s辅助预测 (3路合并)
        self.s_proj = nn.Linear(embed_dim * 3, embed_dim)
        self.s_out = nn.Linear(embed_dim, output_dim)

        # V6: 逐模态特有预测 (每个s流独立的梯度路径)
        self.l_out = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, output_dim),
        )
        self.v_out = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, output_dim),
        )
        self.a_out = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, output_dim),
        )

    def _attention_pool(self, x, attn_weight):
        scores = attn_weight(x).squeeze(-1)
        weights = F.softmax(scores, dim=0)
        pooled = (x * weights.unsqueeze(-1)).sum(dim=0)
        return pooled

    def forward(self, s_l, s_v, s_a, c):
        # 1. 注意力池化: [S,B,D] → [B,D]
        s_l_p = self._attention_pool(s_l, self.attn_pool_l)
        s_v_p = self._attention_pool(s_v, self.attn_pool_v)
        s_a_p = self._attention_pool(s_a, self.attn_pool_a)
        c_p = self._attention_pool(c, self.attn_pool_c)

        # 2. s↔c 门控信息交换
        gate_l_val = torch.sigmoid(self.gate_s_l(torch.cat([s_l_p, c_p], dim=-1)))
        s_l_enriched = s_l_p + gate_l_val * c_p

        gate_v_val = torch.sigmoid(self.gate_s_v(torch.cat([s_v_p, c_p], dim=-1)))
        s_v_enriched = s_v_p + gate_v_val * c_p

        gate_a_val = torch.sigmoid(self.gate_s_a(torch.cat([s_a_p, c_p], dim=-1)))
        s_a_enriched = s_a_p + gate_a_val * c_p

        s_pooled = (s_l_enriched + s_v_enriched + s_a_enriched) / 3.0
        gate_c_val = torch.sigmoid(self.gate_c(torch.cat([c_p, s_pooled], dim=-1)))
        c_enriched = c_p + gate_c_val * s_pooled

        # 3. 融合预测
        fused = torch.cat([s_l_enriched, s_v_enriched, s_a_enriched, c_enriched], dim=-1)
        fused = F.gelu(self.proj(fused))
        fused = F.dropout(fused, p=self.dropout, training=self.training)
        fused = self.norm(fused)
        output = self.out(fused)

        # 4. c辅助预测
        logits_c = self.c_out(F.gelu(self.c_proj(c_enriched)))

        # 5. s辅助预测 (3路合并)
        s_cat = torch.cat([s_l_enriched, s_v_enriched, s_a_enriched], dim=-1)
        logits_s = self.s_out(F.gelu(self.s_proj(s_cat)))

        # 6. V6: 逐模态特有预测 — 每个s流直接监督
        logits_l = self.l_out(s_l_p)  # 仅从文本特有特征预测
        logits_v = self.v_out(s_v_p)  # 仅从视觉特有特征预测
        logits_a = self.a_out(s_a_p)  # 仅从音频特有特征预测

        return output, logits_c, logits_s, logits_l, logits_v, logits_a


# ============================================================
# 6. Orthogonal Regularization (保持不变)
# ============================================================

def orth_regularization(s_l, s_v, s_a, c):
    """
    V3/V5正交正则: 使用|cos|替代cos², 正确处理负相关

    V2问题: cos²无法区分正相关和负相关
    V3修复: 使用|cos|, 无论正负都惩罚
    """
    c_norm = F.normalize(c[-1], dim=-1)  # [B, D]
    cos_l = F.cosine_similarity(s_l[-1], c_norm, dim=-1).abs().mean()
    cos_v = F.cosine_similarity(s_v[-1], c_norm, dim=-1).abs().mean()
    cos_a = F.cosine_similarity(s_a[-1], c_norm, dim=-1).abs().mean()
    return (cos_l + cos_v + cos_a) / 3.0
