"""
IDR V3 Modules: Interact-Decompose-Fuse 架构核心模块
====================================================
V2→V3关键改进:
1. Gate分离投影: W_h·h + W_c·c + bias (V2为cat([h,c])→Linear)
2. Gate偏置初始化-1.0: sigmoid≈0.27, 初始偏向"特有"
3. |cos|替代cos²正交正则: 正确处理负相关
4. CrossAttentionFusion: s-c双向交叉注意力融合
5. 简化MLP: 4D→2D→1 (V2为4D→2D→2D→1)
6. Mixup正则: 特征级broken Mixup (对抗训练式)

模块列表:
1. CrossModalInteraction   - 跨模态全交互 (V3: 1层)
2. ResidualDecomposition   - 残差分解 (V3: 分离投影gate+|cos|正交)
3. IterativeRefinement     - 迭代精炼 (V3: 支持num_iters=0禁用)
4. CrossAttentionFusion    - s-c交叉注意力融合预测 (V3: 新融合)
5. orth_regularization     - 正交正则 (V3: |cos|替代cos²)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Cross-Modal Interaction Layer
# ============================================================

class CrossModalInteraction(nn.Module):
    """
    跨模态全交互: 3模态全交叉注意力
    
    V3: 默认1层交互, 减少参数防止过拟合
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            CrossModalInteractionLayer(embed_dim, num_heads, dropout)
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


class CrossModalInteractionLayer(nn.Module):
    """单层跨模态交互: 全交叉注意力 + FFN"""
    def __init__(self, embed_dim, num_heads=10, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.norm_l = nn.LayerNorm(embed_dim)
        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_a = nn.LayerNorm(embed_dim)
        # 每个模态独立FFN
        self.ffn_l = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_v = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_a = nn.Sequential(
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
        S = h_l.size(0)
        # 拼接3个模态: [3S, B, D]
        combined = torch.cat([h_l, h_v, h_a], dim=0)
        # 全交互: 每个token可以attend到3个模态的所有token
        attn_out, _ = self.cross_attn(combined, combined, combined)
        # 残差连接 + LayerNorm (分离回3个模态)
        h_l_out = self.norm_l(h_l + attn_out[:S])
        h_v_out = self.norm_v(h_v + attn_out[S:2*S])
        h_a_out = self.norm_a(h_a + attn_out[2*S:])
        # FFN + 残差
        h_l_out = self.ffn_norm_l(h_l_out + self.ffn_l(h_l_out))
        h_v_out = self.ffn_norm_v(h_v_out + self.ffn_v(h_v_out))
        h_a_out = self.ffn_norm_a(h_a_out + self.ffn_a(h_a_out))
        return h_l_out, h_v_out, h_a_out


# ============================================================
# 2. Residual Decomposition Layer
# ============================================================

class ResidualDecomposition(nn.Module):
    """
    V3残差分解: 分离投影Gate + |cos|正交
    
    V2→V3关键修改:
    1. Gate分离投影: W_h·h + W_c·c + bias (V2为cat([h,c])→Linear)
       - h和c各自有独立投影, 梯度信号更强
    2. Gate偏置初始化-1.0: sigmoid≈0.27, 初始偏向"特有", 保留更多独有信息
    3. 移除温度退火: 减少超参数, 简化gate
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, gate_bias=-1.0):
        super().__init__()
        self.embed_dim = embed_dim
        # 共享提取器: 跨模态注意力找共同模式
        self.shared_query_proj = nn.Linear(embed_dim, embed_dim)
        self.shared_cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.shared_norm = nn.LayerNorm(embed_dim)
        # FFN for shared representation
        self.shared_ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.shared_ffn_norm = nn.LayerNorm(embed_dim)
        
        # V3: Gate分离投影 W_h·h + W_c·c + bias
        self.gate_h_l = nn.Linear(embed_dim, embed_dim)
        self.gate_h_v = nn.Linear(embed_dim, embed_dim)
        self.gate_h_a = nn.Linear(embed_dim, embed_dim)
        self.gate_c_l = nn.Linear(embed_dim, embed_dim)
        self.gate_c_v = nn.Linear(embed_dim, embed_dim)
        self.gate_c_a = nn.Linear(embed_dim, embed_dim)
        
        # V3: bias=-1.0, gate初始≈0.27 (偏向特有, 保留更多独有信息)
        self.gate_bias_l = nn.Parameter(torch.tensor(gate_bias))
        self.gate_bias_v = nn.Parameter(torch.tensor(gate_bias))
        self.gate_bias_a = nn.Parameter(torch.tensor(gate_bias))
        
        self.norm_s_l = nn.LayerNorm(embed_dim)
        self.norm_s_v = nn.LayerNorm(embed_dim)
        self.norm_s_a = nn.LayerNorm(embed_dim)
    
    def forward(self, h_l, h_v, h_a):
        """
        输入: h_l, h_v, h_a [S, B, D] (交互后的表示)
        输出: s_l, s_v, s_a, c [S, B, D], gate_info dict
        """
        # Step A: 提取共享表示
        shared_query = (h_l + h_v + h_a) / 3.0  # [S, B, D]
        shared_query = self.shared_query_proj(shared_query)
        
        kv = torch.cat([h_l, h_v, h_a], dim=0)  # [3S, B, D]
        
        c, _ = self.shared_cross_attn(shared_query, kv, kv)  # [S, B, D]
        c = self.shared_norm(shared_query + c)
        c = self.shared_ffn_norm(c + self.shared_ffn(c))
        
        # Step B: V3分离投影Gate
        # gate_m = σ(W_h_m(h_m) + W_c_m(c) + bias_m)
        gate_l_val = torch.sigmoid(
            self.gate_h_l(h_l) + self.gate_c_l(c) + self.gate_bias_l
        )
        gate_v_val = torch.sigmoid(
            self.gate_h_v(h_v) + self.gate_c_v(c) + self.gate_bias_v
        )
        gate_a_val = torch.sigmoid(
            self.gate_h_a(h_a) + self.gate_c_a(c) + self.gate_bias_a
        )
        
        # s = h - gate ⊙ c
        s_l = self.norm_s_l(h_l - gate_l_val * c)
        s_v = self.norm_s_v(h_v - gate_v_val * c)
        s_a = self.norm_s_a(h_a - gate_a_val * c)
        
        gate_info = {
            'gate_l_mean': gate_l_val.mean().detach(),
            'gate_v_mean': gate_v_val.mean().detach(),
            'gate_a_mean': gate_a_val.mean().detach(),
        }
        
        return s_l, s_v, s_a, c, gate_info


# ============================================================
# 3. Gated Cross Attention (for IterativeRefinement)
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
        # 偏置初始化为0: gate初始≈0.5, 增强从温和开始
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
# 4. Iterative Refinement Layer
# ============================================================

class IterativeRefinement(nn.Module):
    """
    迭代精炼: 支持 num_iters=0 禁用 (V3: 默认禁用以减少过拟合)
    
    V3变更: 默认num_iters=0, 在模型forward中跳过此层
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, num_iters=0):
        super().__init__()
        self.num_iters = num_iters
        
        for i in range(num_iters):
            # s特征语言引导: v←l, a←l
            setattr(self, f's2v_{i}', GatedCrossAttention(embed_dim, num_heads, dropout))
            setattr(self, f's2a_{i}', GatedCrossAttention(embed_dim, num_heads, dropout))
            # s_l self-attention增强 (语言特有信息也需要精炼)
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
            
            # c特征self-attention + FFN增强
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
            
            # 重新分解的gate (每轮独立的gate, 偏置0.5)
            for m_name in ['l', 'v', 'a']:
                gate = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.Sigmoid())
                nn.init.constant_(gate[0].bias, 0.5)
                setattr(self, f'rgate_{m_name}_{i}', gate)
                setattr(self, f'rnorm_s_{m_name}_{i}', nn.LayerNorm(embed_dim))
            setattr(self, f'rnorm_c_{i}', nn.LayerNorm(embed_dim))
            
            # 残差跳跃连接缩放因子
            setattr(self, f'residual_alpha_{i}', nn.Parameter(torch.tensor(0.1)))
    
    def forward(self, s_l, s_v, s_a, c):
        """
        输入: s_l, s_v, s_a, c [S, B, D]
        输出: s_l*, s_v*, s_a*, c* [S, B, D], gate_info dict
        """
        gate_info = {}
        # 保存原始输入用于残差跳跃
        s_l_orig, s_v_orig, s_a_orig, c_orig = s_l, s_v, s_a, c
        
        for i in range(self.num_iters):
            # ① s特征增强
            # s_v, s_a: 语言引导增强
            s_v = getattr(self, f's2v_{i}')(s_v, s_l)
            s_a = getattr(self, f's2a_{i}')(s_a, s_l)
            # s_l: self-attention增强
            s_l_attn, _ = getattr(self, f's_l_self_{i}')(s_l, s_l, s_l)
            s_l = getattr(self, f's_l_norm_{i}')(s_l + s_l_attn)
            s_l = getattr(self, f's_l_ffn_norm_{i}')(s_l + getattr(self, f's_l_ffn_{i}')(s_l))
            
            # ② c特征self-attention + FFN增强
            c_attn, _ = getattr(self, f'c_self_{i}')(c, c, c)
            c = getattr(self, f'c_norm_{i}')(c + c_attn)
            c = getattr(self, f'c_ffn_norm_{i}')(c + getattr(self, f'c_ffn_{i}')(c))
            
            # ③ 重新分解: 从增强后的(s+c)中重新提取s和c
            # h_m_recon = s_m + c (增强后的完整表示)
            # s_m_new = h_m_recon - gate_m(h_m_recon, c) ⊙ c
            for m_name, s_m in [('l', s_l), ('v', s_v), ('a', s_a)]:
                h_m = s_m + c  # 增强后的完整表示
                gate = getattr(self, f'rgate_{m_name}_{i}')(torch.cat([h_m, c], dim=-1))
                s_new = getattr(self, f'rnorm_s_{m_name}_{i}')(h_m - gate * c)
                gate_info[f'refine_gate_{m_name}_{i}'] = gate.mean().detach()
                if m_name == 'l': s_l = s_new
                elif m_name == 'v': s_v = s_new
                else: s_a = s_new
            
            c = getattr(self, f'rnorm_c_{i}')(c)
            
            # ④ 残差跳跃连接: 添加原始s/c的缩放残差
            # 防止多层迭代后s/c偏离原始表示太远
            alpha = torch.sigmoid(getattr(self, f'residual_alpha_{i}'))
            s_l = s_l + alpha * s_l_orig
            s_v = s_v + alpha * s_v_orig
            s_a = s_a + alpha * s_a_orig
            c = c + alpha * c_orig
            
            gate_info[f'refine_residual_alpha_{i}'] = alpha.detach()
        
        return s_l, s_v, s_a, c, gate_info


# ============================================================
# 5. Cross-Attention Fusion + Prediction
# ============================================================

class CrossAttentionFusion(nn.Module):
    """
    V3: s-c双向交叉注意力融合
    
    核心思想: s(特有)和c(共享)通过交叉注意力互相增强
    - s→c: s特征作为Query, c作为Key/Value → s获得共享上下文
    - c→s: c特征作为Query, s作为Key/Value → c获得特有细节
    
    数据流:
    1. 序列注意力池化: [S,B,D] → [B,D] (4路各自池化)
    2. s→c交叉注意力: 每个s_m从c中获取共享上下文, 残差连接
    3. c→s交叉注意力: c从s中获取特有细节, 残差连接
    4. 融合: cat(s_enhanced_l, s_enhanced_v, s_enhanced_a, c_enhanced) → MLP → output
    5. 辅助预测: c→logits_c, s→logits_s
    """
    def __init__(self, embed_dim, output_dim=1, dropout=0.5):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 序列注意力池化: 学习每个时间步的重要性
        self.attn_pool_l = nn.Linear(embed_dim, 1)
        self.attn_pool_v = nn.Linear(embed_dim, 1)
        self.attn_pool_a = nn.Linear(embed_dim, 1)
        self.attn_pool_c = nn.Linear(embed_dim, 1)
        
        # ===== s→c交叉注意力: s从c获取共享上下文 =====
        self.s_l_cross = nn.MultiheadAttention(
            embed_dim, num_heads=5, dropout=dropout, batch_first=False
        )
        self.s_l_cross_norm = nn.LayerNorm(embed_dim)
        
        self.s_v_cross = nn.MultiheadAttention(
            embed_dim, num_heads=5, dropout=dropout, batch_first=False
        )
        self.s_v_cross_norm = nn.LayerNorm(embed_dim)
        
        self.s_a_cross = nn.MultiheadAttention(
            embed_dim, num_heads=5, dropout=dropout, batch_first=False
        )
        self.s_a_cross_norm = nn.LayerNorm(embed_dim)
        
        # ===== c→s交叉注意力: c从s获取特有细节 =====
        self.c_cross = nn.MultiheadAttention(
            embed_dim, num_heads=5, dropout=dropout, batch_first=False
        )
        self.c_cross_norm = nn.LayerNorm(embed_dim)
        
        # ===== 最终预测 =====
        # 拼接 [s_enh_l, s_enh_v, s_enh_a, c_enh] → [B, 4D]
        self.proj = nn.Linear(embed_dim * 4, embed_dim * 2)
        self.out = nn.Linear(embed_dim * 2, output_dim)
        self.norm = nn.LayerNorm(embed_dim * 2)
        self.dropout = dropout
        
        # c辅助预测
        self.c_proj = nn.Linear(embed_dim, embed_dim)
        self.c_out = nn.Linear(embed_dim, output_dim)
        
        # s辅助预测
        self.s_proj = nn.Linear(embed_dim * 3, embed_dim)
        self.s_out = nn.Linear(embed_dim, output_dim)
    
    def _attention_pool(self, x, attn_weight):
        """注意力池化: x [S, B, D] → pooled [B, D]"""
        scores = attn_weight(x).squeeze(-1)  # [S, B]
        weights = F.softmax(scores, dim=0)    # [S, B]
        pooled = (x * weights.unsqueeze(-1)).sum(dim=0)  # [B, D]
        return pooled
    
    def forward(self, s_l, s_v, s_a, c):
        """
        输入: s_l, s_v, s_a, c [S, B, D]
        输出: output_logit, logits_c, logits_s (all [B, 1])
        """
        # 1. 注意力池化
        s_l_p = self._attention_pool(s_l, self.attn_pool_l)  # [B, D]
        s_v_p = self._attention_pool(s_v, self.attn_pool_v)
        s_a_p = self._attention_pool(s_a, self.attn_pool_a)
        c_p = self._attention_pool(c, self.attn_pool_c)
        
        # 2. s→c交叉注意力: 每个s_m从c中获取共享上下文
        # Q=s_m, K=V=c, 残差连接
        c_kv = c_p.unsqueeze(0)  # [1, B, D]
        
        s_l_q = s_l_p.unsqueeze(0)  # [1, B, D]
        s_l_attn, _ = self.s_l_cross(s_l_q, c_kv, c_kv)
        s_l_enhanced = self.s_l_cross_norm(s_l_p + s_l_attn.squeeze(0))  # [B, D]
        
        s_v_q = s_v_p.unsqueeze(0)
        s_v_attn, _ = self.s_v_cross(s_v_q, c_kv, c_kv)
        s_v_enhanced = self.s_v_cross_norm(s_v_p + s_v_attn.squeeze(0))
        
        s_a_q = s_a_p.unsqueeze(0)
        s_a_attn, _ = self.s_a_cross(s_a_q, c_kv, c_kv)
        s_a_enhanced = self.s_a_cross_norm(s_a_p + s_a_attn.squeeze(0))
        
        # 3. c→s交叉注意力: c从s中获取特有细节
        # Q=c, K=V=cat(s_l, s_v, s_a) 沿序列维度
        s_kv = torch.cat([s_l_p, s_v_p, s_a_p], dim=0).view(3, -1, self.embed_dim)  # [3, B, D]
        c_q = c_p.unsqueeze(0)  # [1, B, D]
        c_attn, _ = self.c_cross(c_q, s_kv, s_kv)
        c_enhanced = self.c_cross_norm(c_p + c_attn.squeeze(0))  # [B, D]
        
        # 4. 融合: 拼接 + MLP
        fused = torch.cat([s_l_enhanced, s_v_enhanced, s_a_enhanced, c_enhanced], dim=-1)  # [B, 4D]
        fused = F.gelu(self.proj(fused))
        fused = F.dropout(fused, p=self.dropout, training=self.training)
        fused = self.norm(fused)
        output = self.out(fused)
        
        # 5. c辅助预测
        logits_c = self.c_out(F.gelu(self.c_proj(c_enhanced)))
        
        # 6. s辅助预测
        s_cat = torch.cat([s_l_enhanced, s_v_enhanced, s_a_enhanced], dim=-1)
        logits_s = self.s_out(F.gelu(self.s_proj(s_cat)))
        
        return output, logits_c, logits_s


# ============================================================
# 6. Orthogonal Regularization (轻量正交正则)
# ============================================================

def orth_regularization(s_l, s_v, s_a, c):
    """
    V3正交正则: 使用|cos|替代cos², 正确处理负相关
    
    V2问题: cos²无法区分正相关和负相关
      - V2训练中s-c_cos≈-0.25, 但cos²=0.0625很小
      - 正则认为"已正交"但实际是反向相关!
    
    V3修复: 使用|cos|, 无论正负都惩罚
      - |cos|=0.25意味着25%的信息重叠, 需要继续分解
    """
    c_norm = F.normalize(c[-1], dim=-1)  # [B, D]
    cos_l = F.cosine_similarity(s_l[-1], c_norm, dim=-1).abs().mean()
    cos_v = F.cosine_similarity(s_v[-1], c_norm, dim=-1).abs().mean()
    cos_a = F.cosine_similarity(s_a[-1], c_norm, dim=-1).abs().mean()
    return (cos_l + cos_v + cos_a) / 3.0
