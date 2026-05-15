"""
LCEF Modules: Language-Centric Enhancement Fusion
==================================================
完全替代 IDR 的残差分解范式, 采用 DLF 语言中心解耦 + CMGA Forget Gate

模块列表:
1. LanguageGuidedInteraction   - 语言引导交互 + CMGA Forget Gate
2. FeatureDisentanglement      - DLF-style 投影解耦 (Relevant/Irrelevant)
3. LanguageCentricEnhancement  - 语言中心增强 (替代 IterativeRefinement)
4. GatedFusion                 - 门控融合预测 (简化版, 无逐模态头)
5. disen_orth_loss             - 解耦正交损失 |cos(rel, irr)|
6. disen_recon_loss            - 解耦重构损失 MSE(rel+irr, h)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Language-Guided Interaction with CMGA Forget Gates
# ============================================================

class LanguageGuidedInteraction(nn.Module):
    """
    语言引导跨模态交互 + CMGA Forget Gate 噪声过滤

    结构:
    - l: self-attention 语言自精炼
    - v←l: cross-attention 视觉从语言获取语义上下文 + Forget Gate 过滤无效交互
    - a←l: cross-attention 音频从语言获取语义上下文 + Forget Gate 过滤无效交互
    - 共享FFN: 3模态共用, 减少参数+增强泛化

    Forget Gate (CMGA-style):
    g = sigmoid(W_g · [h, attn_out] + b_g),  b_g 初始化为 +1.0
    h_out = LayerNorm(h + g * attn_out)
    正偏置确保训练初期 gate≈0.73, 保留大部分交互信息, 逐步学习过滤
    """

    def __init__(self, embed_dim, num_heads=10, dropout=0.1, num_layers=1,
                 forget_gate_bias=1.0):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            LanguageGuidedInteractionLayer(
                embed_dim, num_heads, dropout, forget_gate_bias
            )
            for _ in range(num_layers)
        ])

    def forward(self, h_l, h_v, h_a):
        """
        输入: h_l, h_v, h_a [S, B, D]
        输出: h_l', h_v', h_a' [S, B, D]
        """
        for layer in self.layers:
            h_l_new, h_v_new, h_a_new = layer(h_l, h_v, h_a)
            h_l = h_l + h_l_new
            h_v = h_v + h_v_new
            h_a = h_a + h_a_new
        return h_l, h_v, h_a


class LanguageGuidedInteractionLayer(nn.Module):
    """单层语言引导交互 + Forget Gates"""

    def __init__(self, embed_dim, num_heads=10, dropout=0.1,
                 forget_gate_bias=1.0):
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
        # CMGA Forget Gate: 过滤 v←l 交互中的无效信息
        self.v_forget_gate = nn.Linear(embed_dim * 2, embed_dim)
        nn.init.constant_(self.v_forget_gate.bias, forget_gate_bias)
        self.v_cross_norm = nn.LayerNorm(embed_dim)

        # 音频 ← 语言 交叉注意力
        self.a_cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        # CMGA Forget Gate: 过滤 a←l 交互中的无效信息
        self.a_forget_gate = nn.Linear(embed_dim * 2, embed_dim)
        nn.init.constant_(self.a_forget_gate.bias, forget_gate_bias)
        self.a_cross_norm = nn.LayerNorm(embed_dim)

        # 共享FFN (3模态共用, 减少参数)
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

        # 2. 视觉 ← 语言 + Forget Gate
        v_attn, _ = self.v_cross_attn(h_v, h_l, h_l)
        # CMGA: element-wise gate filters noisy interactions
        v_gate = torch.sigmoid(self.v_forget_gate(torch.cat([h_v, v_attn], dim=-1)))
        h_v = self.v_cross_norm(h_v + v_gate * v_attn)

        # 3. 音频 ← 语言 + Forget Gate
        a_attn, _ = self.a_cross_attn(h_a, h_l, h_l)
        a_gate = torch.sigmoid(self.a_forget_gate(torch.cat([h_a, a_attn], dim=-1)))
        h_a = self.a_cross_norm(h_a + a_gate * a_attn)

        # 4. 共享FFN: 所有模态通过同一个FFN增强
        h_l = self.ffn_norm_l(h_l + self.shared_ffn(h_l))
        h_v = self.ffn_norm_v(h_v + self.shared_ffn(h_v))
        h_a = self.ffn_norm_a(h_a + self.shared_ffn(h_a))

        return h_l, h_v, h_a


# ============================================================
# 2. Feature Disentanglement (DLF-style)
# ============================================================

class FeatureDisentanglement(nn.Module):
    """
    DLF-style 特征解耦: 将每模态分离为 Relevant(语言相关) + Irrelevant(无关)

    核心理念 (来自 DLF AAAI 2025):
    - 文本模态天然与情感语言相关 → rel_t 接近恒等映射
    - 视觉/音频含大量与语言情感无关的噪声 → 投影分离
    - Irrelevant 成分在训练后主动丢弃, 不参与下游预测

    初始化策略:
    - rel_proj: 初始化为近恒等映射 (eye init), 确保训练初期信息不丢失
    - irr_proj: 初始化为小随机权重, 从近零开始逐步学习捕获无关成分
    - 天然满足: rel ≈ h, irr ≈ 0 → rel + irr ≈ h 初始成立

    约束 (在训练循环中计算):
    - 正交: |cos(rel_m, irr_m)| → 0
    - 重构: ||h_m - (rel_m + irr_m)||² → 0
    """

    def __init__(self, embed_dim):
        super().__init__()
        # 每模态独立投影: 语言相关 (relevant) + 无关 (irrelevant)
        self.rel_proj_l = nn.Linear(embed_dim, embed_dim)
        self.irr_proj_l = nn.Linear(embed_dim, embed_dim)
        self.rel_proj_v = nn.Linear(embed_dim, embed_dim)
        self.irr_proj_v = nn.Linear(embed_dim, embed_dim)
        self.rel_proj_a = nn.Linear(embed_dim, embed_dim)
        self.irr_proj_a = nn.Linear(embed_dim, embed_dim)

        # 初始化: rel 近恒等, irr 近零
        for proj in [self.rel_proj_l, self.rel_proj_v, self.rel_proj_a]:
            nn.init.eye_(proj.weight)
            nn.init.zeros_(proj.bias)
        for proj in [self.irr_proj_l, self.irr_proj_v, self.irr_proj_a]:
            nn.init.xavier_uniform_(proj.weight, gain=0.01)
            nn.init.zeros_(proj.bias)

        # LayerNorm 仅用于 rel (保留有用信息的表达稳定性)
        self.rel_norm_l = nn.LayerNorm(embed_dim)
        self.rel_norm_v = nn.LayerNorm(embed_dim)
        self.rel_norm_a = nn.LayerNorm(embed_dim)

    def forward(self, h_l, h_v, h_a):
        """
        输入: h_l, h_v, h_a [S, B, D] (交互后的特征)
        输出: (rel_l, rel_v, rel_a), (irr_l, irr_v, irr_a)
        """
        # 文本: 近恒等 → 大部分信息保留为 "语言相关"
        rel_l = self.rel_norm_l(self.rel_proj_l(h_l))
        irr_l = self.irr_proj_l(h_l)

        # 视觉: 分离语言相关 vs 视觉特有噪声
        rel_v = self.rel_norm_v(self.rel_proj_v(h_v))
        irr_v = self.irr_proj_v(h_v)

        # 音频: 分离语言相关 vs 音频特有噪声
        rel_a = self.rel_norm_a(self.rel_proj_a(h_a))
        irr_a = self.irr_proj_a(h_a)

        return (rel_l, rel_v, rel_a), (irr_l, irr_v, irr_a)


# ============================================================
# 3. Language-Centric Enhancement (替代 IterativeRefinement)
# ============================================================

class LanguageCentricEnhancementLayer(nn.Module):
    """单层语言中心增强: 文本自增强 + V/A←语言增强 + ForgetGate + 共享FFN"""

    def __init__(self, embed_dim, num_heads=10, dropout=0.1,
                 forget_gate_bias=1.0):
        super().__init__()
        # 文本自增强
        self.l_self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.l_self_norm = nn.LayerNorm(embed_dim)

        # 视觉 ← 语言 增强 + Forget Gate
        self.v_enhance_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.v_enhance_gate = nn.Linear(embed_dim * 2, embed_dim)
        nn.init.constant_(self.v_enhance_gate.bias, forget_gate_bias)
        self.v_enhance_norm = nn.LayerNorm(embed_dim)

        # 音频 ← 语言 增强 + Forget Gate
        self.a_enhance_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.a_enhance_gate = nn.Linear(embed_dim * 2, embed_dim)
        nn.init.constant_(self.a_enhance_gate.bias, forget_gate_bias)
        self.a_enhance_norm = nn.LayerNorm(embed_dim)

        # 共享FFN (3模态共用)
        self.shared_ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.l_ffn_norm = nn.LayerNorm(embed_dim)
        self.v_ffn_norm = nn.LayerNorm(embed_dim)
        self.a_ffn_norm = nn.LayerNorm(embed_dim)

    def forward(self, rel_l, rel_v, rel_a):
        # 1. 文本自增强: 语言自我精炼
        l_attn, _ = self.l_self_attn(rel_l, rel_l, rel_l)
        l_enh = self.l_self_norm(rel_l + l_attn)
        l_enh = self.l_ffn_norm(l_enh + self.shared_ffn(l_enh))

        # 2. 视觉 ← 语言增强 + Forget Gate
        v_attn, _ = self.v_enhance_attn(rel_v, rel_l, rel_l)
        v_gate = torch.sigmoid(self.v_enhance_gate(torch.cat([rel_v, v_attn], dim=-1)))
        v_enh = self.v_enhance_norm(rel_v + v_gate * v_attn)
        v_enh = self.v_ffn_norm(v_enh + self.shared_ffn(v_enh))

        # 3. 音频 ← 语言增强 + Forget Gate
        a_attn, _ = self.a_enhance_attn(rel_a, rel_l, rel_l)
        a_gate = torch.sigmoid(self.a_enhance_gate(torch.cat([rel_a, a_attn], dim=-1)))
        a_enh = self.a_enhance_norm(rel_a + a_gate * a_attn)
        a_enh = self.a_ffn_norm(a_enh + self.shared_ffn(a_enh))

        return l_enh, v_enh, a_enh


class LanguageCentricEnhancement(nn.Module):
    """
    语言中心增强: 以文本为核心, 增强非文本模态的语言相关信息

    结构 (支持多层, 层间有 residual skip connection):
    - 文本自增强: self-attention + FFN (语言自我精炼)
    - 视觉←语言: cross-attention(Q=v_rel, KV=l_rel) + ForgetGate + 共享FFN
    - 音频←语言: cross-attention(Q=a_rel, KV=l_rel) + ForgetGate + 共享FFN

    理念: 语言是情感的锚点 (来自 DLF), 非文本模态需要语言引导来增强其
          语言相关成分的表达能力
    """

    def __init__(self, embed_dim, num_heads=10, dropout=0.1,
                 forget_gate_bias=1.0, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            LanguageCentricEnhancementLayer(
                embed_dim, num_heads, dropout, forget_gate_bias
            )
            for _ in range(num_layers)
        ])

    def forward(self, rel_l, rel_v, rel_a):
        """
        输入: rel_l, rel_v, rel_a [S, B, D] (解耦后的相关成分)
        输出: l_enh, v_enh, a_enh [S, B, D] (增强后的相关特征)
        """
        for layer in self.layers:
            l_new, v_new, a_new = layer(rel_l, rel_v, rel_a)
            rel_l = rel_l + l_new
            rel_v = rel_v + v_new
            rel_a = rel_a + a_new
        return rel_l, rel_v, rel_a


# ============================================================
# 4. CrossAttentionFusion (v2: Cross-Attention Pooling)
# ============================================================

class CrossAttentionFusion(nn.Module):
    """
    跨注意力融合预测 (v2 升级: Cross-Attention Pooling)

    相比 v1.1 (独立注意力池化):
    - s_l_p = CrossAttn(Q=s_l, KV=concat(s_v, s_a))  语言查询视觉+音频
    - s_v_p = CrossAttn(Q=s_v, KV=s_l)               视觉查询语言
    - s_a_p = CrossAttn(Q=s_a, KV=s_l)               音频查询语言
    - s_c_p = CrossAttn(Q=s_mean_seq, KV=concat(s_l, s_v, s_a))  共享查询全模态

    之后保留: 标量 gate 交换 + 4路拼接 + MLP 预测 + aux
    参数: ~66K (vs v1.1的~31K, +35K 来自4×CrossAttn + 4×pool_proj)
    """

    def __init__(self, embed_dim, output_dim=1, dropout=0.5, num_heads=10,
                 attn_dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim

        # 跨模态交叉注意力 (替代独立 attn_pool)
        self.cross_attn_l = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_dropout, batch_first=False
        )
        self.cross_attn_v = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_dropout, batch_first=False
        )
        self.cross_attn_a = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_dropout, batch_first=False
        )
        self.cross_attn_c = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=attn_dropout, batch_first=False
        )

        # 池化投影 (交叉注意力后压缩序列维度)
        self.pool_proj_l = nn.Linear(embed_dim, 1)
        self.pool_proj_v = nn.Linear(embed_dim, 1)
        self.pool_proj_a = nn.Linear(embed_dim, 1)
        self.pool_proj_c = nn.Linear(embed_dim, 1)

        # 标量门控: s↔s 信息交换 (保留)
        self.gate_s_l = nn.Linear(embed_dim * 2, 1)
        self.gate_s_v = nn.Linear(embed_dim * 2, 1)
        self.gate_s_a = nn.Linear(embed_dim * 2, 1)
        self.gate_c = nn.Linear(embed_dim * 2, 1)

        # 最终预测 MLP (4路: 3模态特有 + 1共享)
        self.proj = nn.Linear(embed_dim * 4, embed_dim * 2)
        self.out = nn.Linear(embed_dim * 2, output_dim)
        self.norm = nn.LayerNorm(embed_dim * 2)
        self.dropout = dropout

        # 辅助预测: 4路拼接 → 轻量MLP
        self.aux_proj = nn.Linear(embed_dim * 4, embed_dim)
        self.aux_out = nn.Linear(embed_dim, output_dim)

    def _attention_pool(self, x, attn_weight):
        """序列注意力池化: [S, B, D] → [B, D]"""
        scores = attn_weight(x).squeeze(-1)  # [S, B]
        weights = F.softmax(scores, dim=0)    # [S, B]
        pooled = (x * weights.unsqueeze(-1)).sum(dim=0)  # [B, D]
        return pooled

    def forward(self, s_l, s_v, s_a):
        """
        输入: s_l, s_v, s_a [S, B, D] (增强后的语言相关特征)
        输出: output_logit, logits_aux [B, 1]
        """
        # 1. 跨模态交叉注意力池化: [S,B,D] → [B,D]
        # 语言查询视觉+音频
        kv_va = torch.cat([s_v, s_a], dim=0)  # [2S, B, D]
        s_l_cross, _ = self.cross_attn_l(s_l, kv_va, kv_va)
        s_l_p = self._attention_pool(s_l_cross, self.pool_proj_l)

        # 视觉查询语言
        s_v_cross, _ = self.cross_attn_v(s_v, s_l, s_l)
        s_v_p = self._attention_pool(s_v_cross, self.pool_proj_v)

        # 音频查询语言
        s_a_cross, _ = self.cross_attn_a(s_a, s_l, s_l)
        s_a_p = self._attention_pool(s_a_cross, self.pool_proj_a)

        # 共享: 序列均值查询全模态
        s_mean_seq = (s_l + s_v + s_a) / 3.0  # [S, B, D]
        kv_all = torch.cat([s_l, s_v, s_a], dim=0)  # [3S, B, D]
        s_c_cross, _ = self.cross_attn_c(s_mean_seq, kv_all, kv_all)
        s_c_p = self._attention_pool(s_c_cross, self.pool_proj_c)

        # 2. 标量门控信息交换 (用 s_c_p 交叉注意力共享表示)
        gate_l_val = torch.sigmoid(self.gate_s_l(torch.cat([s_l_p, s_c_p], dim=-1)))
        s_l_enh = s_l_p + gate_l_val * s_c_p

        gate_v_val = torch.sigmoid(self.gate_s_v(torch.cat([s_v_p, s_c_p], dim=-1)))
        s_v_enh = s_v_p + gate_v_val * s_c_p

        gate_a_val = torch.sigmoid(self.gate_s_a(torch.cat([s_a_p, s_c_p], dim=-1)))
        s_a_enh = s_a_p + gate_a_val * s_c_p

        gate_c_val = torch.sigmoid(self.gate_c(torch.cat([s_c_p, s_c_p], dim=-1)))
        s_c_enh = s_c_p + gate_c_val * s_c_p

        # 3. 融合预测: 4路增强特征拼接 → MLP
        fused = torch.cat([s_l_enh, s_v_enh, s_a_enh, s_c_enh], dim=-1)  # [B, 4D]
        fused = F.gelu(self.proj(fused))                                   # [B, 2D]
        fused = F.dropout(fused, p=self.dropout, training=self.training)
        fused = self.norm(fused)
        output = self.out(fused)                                            # [B, 1]

        # 4. 辅助预测
        aux_cat = torch.cat([s_l_enh, s_v_enh, s_a_enh, s_c_enh], dim=-1)
        logits_aux = self.aux_out(F.gelu(self.aux_proj(aux_cat)))

        return output, logits_aux, s_l_enh, s_v_enh, s_a_enh, s_c_enh


# ============================================================
# 5. Disentanglement Regularization Losses
# ============================================================

def disen_orth_loss(rel_l, rel_v, rel_a, irr_l, irr_v, irr_a):
    """
    解耦正交损失: |cos(rel, irr)| → 0

    使用 |cos| 而非 cos², 正确处理负相关 (V3 验证)
    取序列最后一帧的 cls/token 级特征计算余弦相似度
    """
    def _orth(r, i):
        r_norm = F.normalize(r[-1], dim=-1)  # [B, D]
        i_norm = F.normalize(i[-1], dim=-1)
        return F.cosine_similarity(r_norm, i_norm, dim=-1).abs().mean()

    return (_orth(rel_l, irr_l) + _orth(rel_v, irr_v) + _orth(rel_a, irr_a)) / 3.0


def disen_recon_loss(h_l, h_v, h_a, rel_l, rel_v, rel_a, irr_l, irr_v, irr_a):
    """
    解耦重构损失: MSE(rel + irr, h) → 0

    保证 rel + irr ≈ h, 即分解不丢失信息。
    初始时 rel≈h, irr≈0, 天然满足; 训练中逐渐学习有意义的分离。
    """
    recon_l = F.mse_loss(rel_l + irr_l, h_l)
    recon_v = F.mse_loss(rel_v + irr_v, h_v)
    recon_a = F.mse_loss(rel_a + irr_a, h_a)
    return (recon_l + recon_v + recon_a) / 3.0


# ============================================================
# 6. Cross-Modal Contrastive Alignment Loss (Run 5 新增)
# ============================================================

def cross_modal_contrastive_loss(rel_l, rel_v, rel_a, temperature=0.07):
    """
    跨模态 InfoNCE 对比对齐损失 (基于知识库 M2CL/DLF 设计)

    核心思想:
    - 同一样本的 rel_l, rel_v, rel_a 应该语义相近 (都是"语言相关"的情感成分)
    - 不同样本的 rel 应该相互远离
    - 以语言(rel_l)为锚点, 拉近视觉和音频的对齐

    数学:
    L_lv = InfoNCE(rel_l_pool, rel_v_pool), 对角为正样本对
    L_la = InfoNCE(rel_l_pool, rel_a_pool)

    参考: M2CL (TKDE 2023) 多层次对比, DLF (AAAI 2025) 语言中心对齐
    """
    # 序列池化: [S, B, D] → [B, D]
    l_pool = rel_l.mean(dim=0)
    v_pool = rel_v.mean(dim=0)
    a_pool = rel_a.mean(dim=0)

    # L2 归一化 (对比学习标准操作)
    l_pool = F.normalize(l_pool, dim=-1)
    v_pool = F.normalize(v_pool, dim=-1)
    a_pool = F.normalize(a_pool, dim=-1)

    B = l_pool.size(0)
    targets = torch.arange(B, device=l_pool.device)

    # L ↔ V 双向 InfoNCE
    sim_lv = torch.matmul(l_pool, v_pool.T) / temperature
    loss_l2v = F.cross_entropy(sim_lv, targets)
    loss_v2l = F.cross_entropy(sim_lv.T, targets)
    loss_lv = (loss_l2v + loss_v2l) / 2.0

    # L ↔ A 双向 InfoNCE
    sim_la = torch.matmul(l_pool, a_pool.T) / temperature
    loss_l2a = F.cross_entropy(sim_la, targets)
    loss_a2l = F.cross_entropy(sim_la.T, targets)
    loss_la = (loss_l2a + loss_a2l) / 2.0

    return (loss_lv + loss_la) / 2.0
