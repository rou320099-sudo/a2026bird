"""
CMDA-Net v2: Cross-Modal Disentangled Alignment Network
核心模块集:
1. VICRegLoss - 方差-协方差-不变性解耦约束 (替代MI估计器+cosine正交)
2. GatedCrossAttention - 门控跨模态注意力 (替代TokenAlignment)
3. RefinementLayer - 交错精炼层 (s-c双向精炼, 核心创新)
4. OTAlignment - 最优传输分布对齐 (替代HingeLoss)
5. QualityGateFusion - 质量门控融合 (简化CausalGate, 去反事实)
6. UnifiedCrossModalLayer - 统一跨模态层 (合并L5精炼+L8 LFA, 消除冗余)

v2变更:
- VICReg返回分量(var/cov/inv)用于监控
- 新增UnifiedCrossModalLayer: 合并L5的GatedCrossAttn和L8的LFA+memory self-att
- 去掉s_encoder双重用途, 重构验证用独立轻量编码器
- OTAlignment增加梯度稳定性(eps裁剪)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. VICReg Loss (Bardes et al., ICLR 2022)
# ============================================================

class VICRegLoss(nn.Module):
    """
    VICReg解耦约束: 方差项(防坍缩) + 协方差项(去相关) + 不变性项(对齐c)
    
    v2: forward返回分量字典, 便于监控每项的贡献
    """
    def __init__(self, lambda_var=25.0, lambda_cov=1.0, lambda_inv=1.0):
        super().__init__()
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.lambda_inv = lambda_inv

    def _variance_loss(self, z, eps=1e-4):
        """方差项: 每个维度标准差≥1, 防止特征坍缩"""
        std_z = torch.sqrt(z.var(dim=0) + eps)
        loss = torch.mean(F.relu(1.0 - std_z))
        return loss

    def _covariance_loss(self, z):
        """协方差项: 非对角元素趋零, 去相关"""
        n, d = z.shape
        z_centered = z - z.mean(dim=0)
        cov = (z_centered.T @ z_centered) / (n - 1)
        off_diag = cov.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten()
        loss = off_diag.pow(2).sum() / d
        return loss

    def _invariance_loss(self, z1, z2):
        """不变性项: MSE最小化, 对齐不同模态的共享特征"""
        return F.mse_loss(z1, z2)

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        """
        v3: 输入支持两种格式
        - 序列级: [batch, seq, dim] → 展平为 [batch*seq, dim] 再计算
        - 时间步级: [batch, dim] → 直接计算
        
        序列级是关键改进: batch=16时, 仅用最后时间步只有16个样本估计50维协方差,
        矩阵秩最多15, 方差/协方差估计噪声极大。展平为 batch*seq≈736 个样本后,
        VICReg才能有效工作。
        
        返回: (vicreg_loss, components_dict)
        """
        # v3: 展平序列维度, 解决batch=16下VICReg估计不准的根本问题
        # 如果输入是3D [batch, seq, dim], 展平为 [batch*seq, dim]
        if s_l.dim() == 3:
            s_l = s_l.reshape(-1, s_l.size(-1))
            s_v = s_v.reshape(-1, s_v.size(-1))
            s_a = s_a.reshape(-1, s_a.size(-1))
            c_l = c_l.reshape(-1, c_l.size(-1))
            c_v = c_v.reshape(-1, c_v.size(-1))
            c_a = c_a.reshape(-1, c_a.size(-1))
        
        # v3: L2归一化, 防止特征幅度影响方差估计
        s_l = F.normalize(s_l, dim=-1)
        s_v = F.normalize(s_v, dim=-1)
        s_a = F.normalize(s_a, dim=-1)
        c_l = F.normalize(c_l, dim=-1)
        c_v = F.normalize(c_v, dim=-1)
        c_a = F.normalize(c_a, dim=-1)
        
        # === s特征: 方差 + 协方差 ===
        var_s_l = self._variance_loss(s_l)
        var_s_v = self._variance_loss(s_v)
        var_s_a = self._variance_loss(s_a)
        var_s = (var_s_l + var_s_v + var_s_a) / 3.0
        
        cov_s_l = self._covariance_loss(s_l)
        cov_s_v = self._covariance_loss(s_v)
        cov_s_a = self._covariance_loss(s_a)
        cov_s = (cov_s_l + cov_s_v + cov_s_a) / 3.0

        # === c特征: 方差 + 协方差 + 不变性 ===
        var_c_l = self._variance_loss(c_l)
        var_c_v = self._variance_loss(c_v)
        var_c_a = self._variance_loss(c_a)
        var_c = (var_c_l + var_c_v + var_c_a) / 3.0
        
        cov_c_l = self._covariance_loss(c_l)
        cov_c_v = self._covariance_loss(c_v)
        cov_c_a = self._covariance_loss(c_a)
        cov_c = (cov_c_l + cov_c_v + cov_c_a) / 3.0
        
        inv_lv = self._invariance_loss(c_l, c_v)
        inv_la = self._invariance_loss(c_l, c_a)
        inv_va = self._invariance_loss(c_v, c_a)
        inv_cc = (inv_lv + inv_la + inv_va) / 3.0

        # === s-c去相关: concat后计算协方差 ===
        sc_l = torch.cat([s_l, c_l], dim=-1)
        sc_v = torch.cat([s_v, c_v], dim=-1)
        sc_a = torch.cat([s_a, c_a], dim=-1)
        cov_sc = (self._covariance_loss(sc_l) + self._covariance_loss(sc_v) + self._covariance_loss(sc_a)) / 3.0

        # === 总损失 ===
        loss = (self.lambda_var * (var_s + var_c)
                + self.lambda_cov * (cov_s + cov_c + cov_sc)
                + self.lambda_inv * inv_cc)

        # 返回分量用于监控
        components = {
            'var_s': var_s.detach(),
            'var_c': var_c.detach(),
            'cov_s': cov_s.detach(),
            'cov_c': cov_c.detach(),
            'cov_sc': cov_sc.detach(),
            'inv_cc': inv_cc.detach(),
        }
        return loss, components


# ============================================================
# 2. Gated Cross Attention
# ============================================================

class GatedCrossAttention(nn.Module):
    """
    门控跨模态注意力: 语言引导的跨模态信息聚合
    
    v2: 返回attention weights用于监控
    """
    def __init__(self, embed_dim, num_heads=5, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=False)
        self.gate = nn.Linear(embed_dim * 2, embed_dim)
        nn.init.constant_(self.gate.bias, 1.0)
        self.gate_act = nn.Sigmoid()
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, query, key_value):
        """
        query: [seq, batch, dim] (语言s_l)
        key_value: [seq, batch, dim] (目标模态s_v或s_a)
        返回: enhanced [seq, batch, dim]
        """
        attn_out, _ = self.cross_attn(query, key_value, key_value)
        gate_input = torch.cat([query, attn_out], dim=-1)
        gate_val = self.gate_act(self.gate(gate_input))
        enhanced = self.norm(query + gate_val * attn_out)
        return enhanced


# ============================================================
# 3. Unified Cross-Modal Layer (v2: 合并L5+L8)
# ============================================================

class UnifiedCrossModalLayer(nn.Module):
    """
    统一跨模态层: 合并原L5(交错精炼)和L8(LFA跨模态注意力)
    
    设计理念:
    - 原L5和L8都做语言引导的s特征跨模态注意力, 存在功能冗余
    - 合并后只做一次跨模态交互, 同时完成精炼和特征提取
    - 保留L5的s→c信息转移机制(核心创新)
    - 保留L8的memory self-attention(增强各路s表示)
    
    数据流:
    1. GatedCrossAttn: s_v←s_l, s_a←s_l (语言引导增强, 替代原L5+L8的cross-attn)
    2. Memory Self-Attention: s_l/s_v/s_a各自self-att增强 (替代原L8的l_mem/a_mem/v_mem)
    3. 精炼门控: 检测s→c的共享信息泄漏, 转移给c (原L5核心创新)
    """
    def __init__(self, embed_dim, num_heads=5, dropout=0.1):
        super().__init__()
        # Step 1: GatedCrossAttn (合并L5+L8的跨模态注意力)
        self.gate_l2v = GatedCrossAttention(embed_dim, num_heads, dropout)
        self.gate_l2a = GatedCrossAttention(embed_dim, num_heads, dropout)
        
        # Step 2: Memory Self-Attention (替代原L8的l_mem/a_mem/v_mem)
        # 用轻量的self-attention替代完整的TransformerEncoder, 减少参数
        self.mem_self_attn_l = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=False)
        self.mem_norm_l = nn.LayerNorm(embed_dim)
        self.mem_self_attn_v = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=False)
        self.mem_norm_v = nn.LayerNorm(embed_dim)
        self.mem_self_attn_a = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=False)
        self.mem_norm_a = nn.LayerNorm(embed_dim)
        
        # Step 3: 精炼门控 (保留L5核心创新)
        self.refine_gate_l = nn.Linear(embed_dim, embed_dim)
        self.refine_gate_v = nn.Linear(embed_dim, embed_dim)
        self.refine_gate_a = nn.Linear(embed_dim, embed_dim)
        for gate in [self.refine_gate_l, self.refine_gate_v, self.refine_gate_a]:
            nn.init.constant_(gate.bias, 0.0)
        
        self.sigmoid = nn.Sigmoid()
        self.norm_s = nn.LayerNorm(embed_dim)
        self.norm_c = nn.LayerNorm(embed_dim)

    def _memory_self_attn(self, x, attn_module, norm_module):
        """Memory self-attention with residual + LayerNorm"""
        attn_out, _ = attn_module(x, x, x)
        return norm_module(x + attn_out)

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        """
        输入/输出: 全部 [seq, batch, dim]
        返回: s_l', s_v', s_a', c_l', c_v', c_a' (精炼+增强后)
        """
        # Step 1: 语言引导的跨模态增强 (合并原L5+L8的cross-attn)
        s_l_enh = s_l  # 语言本身不变(语言中心原则)
        s_v_enh = self.gate_l2v(s_v, s_l)  # 视觉←语言
        s_a_enh = self.gate_l2a(s_a, s_l)  # 音频←语言
        
        # Step 2: Memory Self-Attention (替代原L8的l_mem/a_mem/v_mem)
        s_l_enh = self._memory_self_attn(s_l_enh, self.mem_self_attn_l, self.mem_norm_l)
        s_v_enh = self._memory_self_attn(s_v_enh, self.mem_self_attn_v, self.mem_norm_v)
        s_a_enh = self._memory_self_attn(s_a_enh, self.mem_self_attn_a, self.mem_norm_a)
        
        # Step 3: 精炼门控 - 从s中提取泄漏的共享信息, 转移给c
        transfer_l = self.sigmoid(self.refine_gate_l(s_l_enh)) * s_l_enh
        transfer_v = self.sigmoid(self.refine_gate_v(s_v_enh)) * s_v_enh
        transfer_a = self.sigmoid(self.refine_gate_a(s_a_enh)) * s_a_enh
        
        # s减去共享 → 更纯粹; c加上共享 → 更完整
        s_l_ref = self.norm_s(s_l_enh - transfer_l)
        s_v_ref = self.norm_s(s_v_enh - transfer_v)
        s_a_ref = self.norm_s(s_a_enh - transfer_a)
        
        c_l_ref = self.norm_c(c_l + transfer_l)
        c_v_ref = self.norm_c(c_v + transfer_v)
        c_a_ref = self.norm_c(c_a + transfer_a)
        
        return s_l_ref, s_v_ref, s_a_ref, c_l_ref, c_v_ref, c_a_ref


# ============================================================
# 4. Refinement Layer (保留用于多层精炼场景)
# ============================================================

class RefinementLayer(nn.Module):
    """
    交错精炼层: s-c双向精炼 (纯精炼, 无LFA功能)
    
    v2: 保留作为UnifiedCrossModalLayer之后可选的额外精炼层
    当num_refine_layers>0时, 在UnifiedCrossModalLayer之后叠加
    """
    def __init__(self, embed_dim, num_heads=5, dropout=0.1):
        super().__init__()
        self.gate_l2v = GatedCrossAttention(embed_dim, num_heads, dropout)
        self.gate_l2a = GatedCrossAttention(embed_dim, num_heads, dropout)

        self.refine_gate_l = nn.Linear(embed_dim, embed_dim)
        self.refine_gate_v = nn.Linear(embed_dim, embed_dim)
        self.refine_gate_a = nn.Linear(embed_dim, embed_dim)
        for gate in [self.refine_gate_l, self.refine_gate_v, self.refine_gate_a]:
            nn.init.constant_(gate.bias, 0.0)

        self.sigmoid = nn.Sigmoid()
        self.norm_s = nn.LayerNorm(embed_dim)
        self.norm_c = nn.LayerNorm(embed_dim)

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        s_l_enh = s_l
        s_v_enh = self.gate_l2v(s_v, s_l)
        s_a_enh = self.gate_l2a(s_a, s_l)

        transfer_l = self.sigmoid(self.refine_gate_l(s_l_enh)) * s_l_enh
        transfer_v = self.sigmoid(self.refine_gate_v(s_v_enh)) * s_v_enh
        transfer_a = self.sigmoid(self.refine_gate_a(s_a_enh)) * s_a_enh

        s_l_ref = self.norm_s(s_l_enh - transfer_l)
        s_v_ref = self.norm_s(s_v_enh - transfer_v)
        s_a_ref = self.norm_s(s_a_enh - transfer_a)

        c_l_ref = self.norm_c(c_l + transfer_l)
        c_v_ref = self.norm_c(c_v + transfer_v)
        c_a_ref = self.norm_c(c_a + transfer_a)

        return s_l_ref, s_v_ref, s_a_ref, c_l_ref, c_v_ref, c_a_ref


# ============================================================
# 5. OT Alignment (最优传输对齐)
# ============================================================

class OTAlignment(nn.Module):
    """
    最优传输分布对齐: 替代HingeLoss
    
    v2: 
    - 降低epsilon(0.1), 让OT更敏锐感知c特征差异
    - 增加niter(5), 提高Sinkhorn收敛精度
    - 添加梯度裁剪防止数值不稳定
    """
    def __init__(self, epsilon=0.1, niter=5):
        super().__init__()
        self.epsilon = epsilon
        self.niter = niter

    def _sinkhorn(self, a, b, M):
        """Sinkhorn-Knopp算法 with 数值稳定性保护"""
        # 裁剪代价矩阵防止exp溢出
        M = torch.clamp(M, min=0, max=10 * self.epsilon)
        K = torch.exp(-M / self.epsilon)
        u = torch.ones_like(a) / a.size(0)
        v = torch.ones_like(b) / b.size(0)

        for _ in range(self.niter):
            u = a / (K @ v + 1e-8)
            v = b / (K.T @ u + 1e-8)

        T = u.unsqueeze(1) * K * v.unsqueeze(0)
        ot_dist = torch.sum(T * M)
        return ot_dist

    def _compute_cost(self, x, y):
        """余弦距离代价矩阵 [batch, batch], 范围[0, 2]"""
        x_norm = F.normalize(x, p=2, dim=1)
        y_norm = F.normalize(y, p=2, dim=1)
        cos_sim = x_norm @ y_norm.T
        M = 1.0 - cos_sim
        M = F.relu(M)
        return M

    def forward(self, c_l, c_v, c_a):
        """
        输入: c特征最后时间步 [batch, dim]
        返回: ot_loss (标量)
        """
        batch = c_l.size(0)
        if batch < 2:
            # batch=1时OT无意义, 返回0
            return torch.tensor(0.0, device=c_l.device, requires_grad=True)
        
        a = torch.ones(batch, device=c_l.device) / batch
        b = torch.ones(batch, device=c_l.device) / batch

        M_lv = self._compute_cost(c_l, c_v)
        M_la = self._compute_cost(c_l, c_a)
        M_va = self._compute_cost(c_v, c_a)

        ot_lv = self._sinkhorn(a, b, M_lv)
        ot_la = self._sinkhorn(a, b, M_la)
        ot_va = self._sinkhorn(a, b, M_va)

        return (ot_lv + ot_la + ot_va) / 3.0


# ============================================================
# 6. Quality Gate Fusion
# ============================================================

class QualityGateFusion(nn.Module):
    """
    质量门控融合: 简化CausalGate, 去掉反事实推理
    
    v3: 
    - 添加可学习温度参数, 防止gate权重退化为均匀分布
    - 返回gate_entropy用于熵正则化(训练循环中惩罚低熵, 鼓励差异化)
    """
    def __init__(self, embed_dim, gate_dim=32, num_modals=4):
        super().__init__()
        self.num_modals = num_modals

        self.quality_net = nn.Sequential(
            nn.Linear(embed_dim, gate_dim),
            nn.ReLU(),
            nn.Linear(gate_dim, 1),
            nn.Sigmoid()
        )

        self.gate_net = nn.Sequential(
            nn.Linear(num_modals, gate_dim),
            nn.ReLU(),
            nn.Linear(gate_dim, num_modals),
        )

        # v3: 可学习温度参数, 初始化为0.5(比1.0更尖锐, 防止均匀分布)
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(0.5)))

        self.self_attn = nn.MultiheadAttention(embed_dim, 5, batch_first=True)

        self.fusion_proj = nn.Linear(embed_dim * num_modals, embed_dim * 2)
        self.fusion_ln = nn.LayerNorm(embed_dim * 2)

    def forward(self, f_l, f_v, f_a, f_c):
        """
        输入: 各模态特征 [batch, embed_dim]
        输出: fused [batch, embed_dim*2], gates [batch, 4], gate_entropy [scalar]
        """
        features = [f_l, f_v, f_a, f_c]

        quality_scores = []
        for f in features:
            q = self.quality_net(f)
            quality_scores.append(q)
        quality_scores = torch.cat(quality_scores, dim=-1)

        # v3: 温度缩放 + Softmax
        temperature = self.log_temperature.exp().clamp(min=0.1, max=5.0)
        gates = F.softmax(self.gate_net(quality_scores) / temperature, dim=-1)

        # v3: 计算gate熵用于正则化
        gate_entropy = -(gates * (gates + 1e-8).log()).sum(dim=-1).mean()

        gated_features = []
        for i, f in enumerate(features):
            gated_features.append(gates[:, i].unsqueeze(1) * f)

        gated_seq = torch.stack(gated_features, dim=1)
        attn_out, _ = self.self_attn(gated_seq, gated_seq, gated_seq)
        attn_out = attn_out.reshape(f_l.size(0), -1)

        fused = self.fusion_proj(attn_out)
        fused = self.fusion_ln(fused)

        return fused, gates, gate_entropy
