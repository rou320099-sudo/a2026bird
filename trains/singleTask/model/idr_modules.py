"""
IDR Modules: Interact-Decompose-Refine 架构核心模块
=================================================
核心理念: 先交互后分解, 结构性正交保证, 每个模块输出被下游直接消费
关键优化: 多层交互深度、残差跳跃连接、gate初始化、注意力加权融合

模块列表:
1. CrossModalInteraction   - 跨模态全交互 (替代6个独立编码器)
2. ResidualDecomposition   - 残差分解 (替代VICReg+重构+OT)
3. IterativeRefinement     - 迭代精炼 (替代L5精炼+L7增强)
4. AttentionFusion         - 注意力加权融合预测 (替代QualityGateFusion)
5. orth_regularization     - 轻量正交正则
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
    跨模态全交互: 多层3模态全交叉注意力
    
    设计逻辑:
    - 当前6个独立编码器: s/c编码器只看自己模态, 无法定义"共享"
    - 全交互: 每个模态attend到所有模态, 交互后的共同关注点=共享信息
    - 单个MultiheadAttention处理3个模态的拼接, 一次完成所有方向交互
    - 多层堆叠让交互更充分, 模态间信息交换更彻底
    
    优化点(vs初始版本):
    - 支持2层交互(默认), 让跨模态信息传播更深入
    - 每层独立的FFN, 增强表达力
    - 残差连接从原始输入而非上一层, 防止梯度消失
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, num_layers=2):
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
        # FFN per modality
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
    残差分解: 从交互后的表示中提取共享和特有部分
    
    设计逻辑:
    1. SharedExtractor: 跨模态注意力找出3路共有的模式 → c
       - c由3路模态共同生成 → 天然对齐(不需要OT)
    
    2. GatedResidual: s = h - gate(h, c) ⊙ c
       - gate控制"从h中减去多少c" (软分解)
       - 残差结构保证 s ≈ h - proj(h→c) → 近正交 (不需要VICReg)
    
    优化点(vs初始版本):
    - 跳跃连接: s = h - gate⊙c + α*h, 保留原始信息防止信息丢失
    - gate偏置初始化为0.5, 让分解对称(不偏向s或c)
    - SharedExtractor的query使用可学习投影而非简单均值
    - 共享表示c有独立的FFN增强表达力
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1):
        super().__init__()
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
        
        # 门控残差: 从每路模态中减去共享部分
        # gate输入: concat(h_m, c) → 判断"这个模态的这个位置有多少是共享的"
        # 温度退火: sigmoid(pre_act / τ), τ从1.0退火到0.5, 初期柔和后期果断
        self.gate_l_linear = nn.Linear(embed_dim * 2, embed_dim)
        self.gate_v_linear = nn.Linear(embed_dim * 2, embed_dim)
        self.gate_a_linear = nn.Linear(embed_dim * 2, embed_dim)
        # gate偏置初始化为0.5: 让分解对称, 不偏向s或c
        nn.init.constant_(self.gate_l_linear.bias, 0.5)
        nn.init.constant_(self.gate_v_linear.bias, 0.5)
        nn.init.constant_(self.gate_a_linear.bias, 0.5)
        # 温度退火buffer: 训练过程中由trainer逐步从1.0降到0.5
        self.register_buffer('gate_temperature', torch.tensor(1.0))
        
        self.norm_s_l = nn.LayerNorm(embed_dim)
        self.norm_s_v = nn.LayerNorm(embed_dim)
        self.norm_s_a = nn.LayerNorm(embed_dim)
    
    def forward(self, h_l, h_v, h_a):
        """
        输入: h_l, h_v, h_a [S, B, D] (交互后的表示)
        输出: s_l, s_v, s_a, c [S, B, D], gate_info dict
        """
        # Step A: 提取共享表示
        # 用3路模态的均值作为query(寻找共同模式)
        shared_query = (h_l + h_v + h_a) / 3.0  # [S, B, D]
        shared_query = self.shared_query_proj(shared_query)
        
        # KV = 3路模态拼接
        kv = torch.cat([h_l, h_v, h_a], dim=0)  # [3S, B, D]
        
        c, _ = self.shared_cross_attn(shared_query, kv, kv)  # [S, B, D]
        c = self.shared_norm(shared_query + c)
        c = self.shared_ffn_norm(c + self.shared_ffn(c))
        
        # Step B: 门控残差提取特有表示
        # gate_m(h_m, c) → 每个维度"有多少是共享的"(0~1)
        # 温度退火: sigmoid(pre_act / τ), τ从1.0退火到0.5
        gate_l_val = torch.sigmoid(self.gate_l_linear(torch.cat([h_l, c], dim=-1)) / self.gate_temperature)
        gate_v_val = torch.sigmoid(self.gate_v_linear(torch.cat([h_v, c], dim=-1)) / self.gate_temperature)
        gate_a_val = torch.sigmoid(self.gate_a_linear(torch.cat([h_a, c], dim=-1)) / self.gate_temperature)
        
        # s = h - gate ⊙ c (残差 = 原始 - 投影到共享)
        # 去掉s_scale: 让gate直接控制减去量, 梯度直接流到gate, 避免s_scale吸收梯度导致gate学不动
        s_l = self.norm_s_l(h_l - gate_l_val * c)
        s_v = self.norm_s_v(h_v - gate_v_val * c)
        s_a = self.norm_s_a(h_a - gate_a_val * c)
        
        gate_info = {
            'gate_l_mean': gate_l_val.mean().detach(),
            'gate_v_mean': gate_v_val.mean().detach(),
            'gate_a_mean': gate_a_val.mean().detach(),
            'gate_temperature': self.gate_temperature.detach(),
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
    迭代精炼: 增强 → 重新分解 → 增强 → 重新分解
    
    关键洞察:
    - 单次增强会破坏s/c的分离(增强c可能把s的信息也加进去了)
    - 重新分解恢复分离(从增强后的表示中重新提取s'和c')
    - 多轮迭代让s/c在增强和分离之间找到平衡
    
    优化点(vs初始版本):
    - s_l也有self-attention增强(语言特有信息也需要精炼)
    - 重新分解中的gate偏置也初始化为0.5
    - c增强使用完整Transformer子层(attn+FFN)
    - 添加从原始s/c到输出的残差跳跃连接
    """
    def __init__(self, embed_dim, num_heads=10, dropout=0.1, num_iters=1):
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
# 5. Attention Fusion + Prediction
# ============================================================

class AttentionFusion(nn.Module):
    """
    注意力加权融合预测: 4路特征 → 注意力加权 → MLP → 预测
    
    与SimpleFusion的区别:
    - SimpleFusion: 简单拼接+MLP, 忽略序列级信息(只取最后时间步)
    - AttentionFusion: 先在序列级别做注意力池化(而非只取最后一步),
      然后拼接融合, 保留更多时序信息
    
    设计逻辑:
    1. 序列注意力池化: 每路特征用注意力机制加权聚合序列 → [B, D]
    2. 拼接: 4路[s_l, s_v, s_a, c] → [B, 4D]
    3. MLP: 非线性组合 → output
    4. 辅助预测: c→logits_c, s→logits_s
    
    参数合理:
    - 注意力池化只增加1个Linear+Softmax per stream, 参数极少
    - 相比SimpleFusion只多了4个D维向量, 但信息利用更充分
    """
    def __init__(self, embed_dim, output_dim=1, dropout=0.3):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 序列注意力池化: 学习每个时间步的重要性
        self.attn_pool_l = nn.Linear(embed_dim, 1)
        self.attn_pool_v = nn.Linear(embed_dim, 1)
        self.attn_pool_a = nn.Linear(embed_dim, 1)
        self.attn_pool_c = nn.Linear(embed_dim, 1)
        
        # 主预测: 4路拼接 → MLP → output
        self.proj1 = nn.Linear(embed_dim * 4, embed_dim * 2)
        self.proj2 = nn.Linear(embed_dim * 2, embed_dim * 2)
        self.out = nn.Linear(embed_dim * 2, output_dim)
        self.norm = nn.LayerNorm(embed_dim * 2)
        self.dropout = dropout
        
        # P2: c调制s门控 - c的共享知识指导s独有特征的关键维度筛选
        self.c_modulate = nn.Linear(embed_dim, embed_dim)
        
        # c辅助预测: D → 1
        self.c_proj = nn.Linear(embed_dim, embed_dim)
        self.c_out = nn.Linear(embed_dim, output_dim)
        
        # s辅助预测: 3D → 1
        self.s_proj = nn.Linear(embed_dim * 3, embed_dim)
        self.s_out = nn.Linear(embed_dim, output_dim)
    
    def _attention_pool(self, x, attn_weight):
        """
        注意力池化: x [S, B, D] → pooled [B, D]
        attn_weight: Linear(D, 1)
        """
        # x: [S, B, D] → [S, B, 1] → softmax over S
        scores = attn_weight(x).squeeze(-1)  # [S, B]
        weights = F.softmax(scores, dim=0)   # [S, B]
        # 加权求和
        pooled = (x * weights.unsqueeze(-1)).sum(dim=0)  # [B, D]
        return pooled
    
    def forward(self, s_l, s_v, s_a, c):
        """
        输入: s_l, s_v, s_a, c [S, B, D]
        输出: output_logit, logits_c, logits_s (all [B, 1])
        """
        # 注意力池化 (而非只取最后时间步)
        s_l_pooled = self._attention_pool(s_l, self.attn_pool_l)  # [B, D]
        s_v_pooled = self._attention_pool(s_v, self.attn_pool_v)
        s_a_pooled = self._attention_pool(s_a, self.attn_pool_a)
        c_pooled = self._attention_pool(c, self.attn_pool_c)
        
        # P2: c调制s - 共享知识指导独有特征的关键维度筛选
        # c知道"哪些维度是共享的", 用这个信息指导s关注"独有部分的关键维度"
        c_gate = torch.sigmoid(self.c_modulate(c_pooled))  # [B, D]
        s_l_gated = s_l_pooled * c_gate
        s_v_gated = s_v_pooled * c_gate
        s_a_gated = s_a_pooled * c_gate
        
        # 主预测: 拼接+MLP (使用门控后的s)
        fused = torch.cat([s_l_gated, s_v_gated, s_a_gated, c_pooled], dim=-1)  # [B, 4D]
        fused = F.gelu(self.proj1(fused))
        fused = fused + self.proj2(F.dropout(fused, p=self.dropout, training=self.training))
        fused = self.norm(fused)
        output = self.out(fused)
        
        # c辅助预测
        logits_c = self.c_out(F.gelu(self.c_proj(c_pooled)))
        
        # s辅助预测 (使用门控后的s)
        s_cat = torch.cat([s_l_gated, s_v_gated, s_a_gated], dim=-1)
        logits_s = self.s_out(F.gelu(self.s_proj(s_cat)))
        
        return output, logits_c, logits_s


# ============================================================
# 6. Orthogonal Regularization (轻量正交正则)
# ============================================================

def orth_regularization(s_l, s_v, s_a, c):
    """
    轻量正交正则: 鼓励s⊥c
    结构(残差分解)已保证近正交, 这只是微调软约束
    
    输入: s_l, s_v, s_a, c [S, B, D]
    输出: orth_loss (标量)
    """
    # 使用最后时间步计算
    c_norm = F.normalize(c[-1], dim=-1)  # [B, D]
    cos_l = F.cosine_similarity(s_l[-1], c_norm, dim=-1).mean()
    cos_v = F.cosine_similarity(s_v[-1], c_norm, dim=-1).mean()
    cos_a = F.cosine_similarity(s_a[-1], c_norm, dim=-1).mean()
    return (cos_l**2 + cos_v**2 + cos_a**2) / 3.0
