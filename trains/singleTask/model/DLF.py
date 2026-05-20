import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder

# ========== CG-MI-Fusion 新增模块 ==========

class MIEstimator(nn.Module):
    """互信息估计网络 (基于MINE方法) - 修复版"""
    def __init__(self, embed_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x1, x2):
        """
        样本级MI估计，保留batch维度信息
        x1, x2: [batch, embed_dim]
        返回: 标量MI估计值
        """
        batch = x1.size(0)
        # 联合分布样本
        joint = torch.cat([x1, x2], dim=-1)  # [batch, embed_dim*2]
        # 边缘分布样本：shuffle x2 打破依赖关系
        perm = torch.randperm(batch, device=x2.device)
        x2_shuffle = x2[perm]
        marginal = torch.cat([x1, x2_shuffle], dim=-1)  # [batch, embed_dim*2]
        # MINE估计: E[T(x1,x2)] - log(E[exp(T(x1,x2'))])
        # 使用logsumexp提高数值稳定性
        t_joint = self.net(joint)  # [batch, 1]
        t_marginal = self.net(marginal)  # [batch, 1]
        mi = t_joint.mean() - torch.logsumexp(t_marginal, dim=0).squeeze() + torch.log(torch.tensor(batch, dtype=torch.float32, device=x1.device))
        return mi

class MIConstraintModule(nn.Module):
    """MI解耦增强模块 - 修复版：每对模态独立估计器"""
    def __init__(self, embed_dim, estimator_dim=128):
        super().__init__()
        # 每对s-c独立估计器，避免模态间干扰
        self.mi_sc_l = MIEstimator(embed_dim, estimator_dim)
        self.mi_sc_v = MIEstimator(embed_dim, estimator_dim)
        self.mi_sc_a = MIEstimator(embed_dim, estimator_dim)
        # c-c一致性也用独立估计器
        self.mi_cc_lv = MIEstimator(embed_dim, estimator_dim)
        self.mi_cc_la = MIEstimator(embed_dim, estimator_dim)

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        # 最小化s-c互信息 (确保解耦)
        mi_sc = self.mi_sc_l(s_l, c_l) + self.mi_sc_v(s_v, c_v) + self.mi_sc_a(s_a, c_a)
        # 最大化c-c互信息 (共享特征一致性)
        mi_cc = self.mi_cc_lv(c_l, c_v) + self.mi_cc_la(c_l, c_a)
        # 归一化MI损失：sigmoid将mi_sc和mi_cc分别映射到[0,1]，再做差
        # 优势：(1) 天然有界[-0.5, 1.0]，无需clamp (2) 始终有梯度，不会被压在边界
        # (3) MI值域归一化后，mi_sc和mi_cc在同一尺度上比较，避免mi_cc主导
        mi_sc_norm = torch.sigmoid(mi_sc)
        mi_cc_norm = torch.sigmoid(mi_cc)
        mi_loss = mi_sc_norm - 0.5 * mi_cc_norm  # 范围[-0.5, 1.0]
        return mi_loss

class TokenAlignmentModule(nn.Module):
    """Token级对齐模块 - 借鉴FMFN"""
    def __init__(self, embed_dim, num_heads=5):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.proj_q = nn.Linear(embed_dim, embed_dim)
        self.proj_k = nn.Linear(embed_dim, embed_dim)
        self.proj_v = nn.Linear(embed_dim, embed_dim)
        self.proj_out = nn.Linear(embed_dim, embed_dim)

    def forward(self, s_l, s_v, s_a):
        """
        输入: s_l, s_v, s_a - [seq_len, batch, embed_dim]
        输出: aligned_v, aligned_a - 对齐后的特征
        """
        seq_len, batch, embed_dim = s_l.size()

        # 语言→视觉 Token对齐
        q_l = self.proj_q(s_l)
        k_v = self.proj_k(s_v)
        v_v = self.proj_v(s_v)

        # 计算Token级相似度 [batch, seq_len, seq_len]
        attn_lv = torch.bmm(q_l.transpose(0,1), k_v.transpose(0,1).transpose(1,2)) / (self.head_dim ** 0.5)
        attn_lv = F.softmax(attn_lv, dim=-1)

        # Token级对齐加权
        aligned_v = torch.bmm(attn_lv, v_v.transpose(0,1))
        aligned_v = self.proj_out(aligned_v.transpose(0,1))

        # 语言→音频 Token对齐
        k_a = self.proj_k(s_a)
        v_a = self.proj_v(s_a)
        attn_la = torch.bmm(q_l.transpose(0,1), k_a.transpose(0,1).transpose(1,2)) / (self.head_dim ** 0.5)
        attn_la = F.softmax(attn_la, dim=-1)
        aligned_a = torch.bmm(attn_la, v_a.transpose(0,1))
        aligned_a = self.proj_out(aligned_a.transpose(0,1))

        return aligned_v, aligned_a

class CausalGatedFusionModule(nn.Module):
    """因果门控融合: 直接门控 + 自注意力 + 反事实推理"""
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_modals = 4  # l, v, a, c

        # 直接门控: 每个模态特征 → 标量重要性 → softmax
        self.gate_proj = nn.Linear(embed_dim, 1)

        # 模态间自注意力
        self.causal_attn = nn.MultiheadAttention(embed_dim, 5, batch_first=True)

        # 融合投影
        self.fusion_proj = nn.Linear(embed_dim * self.num_modals, embed_dim * 2)
        self.causal_proj = nn.Linear(embed_dim, embed_dim * 2)
        self.fusion_ln = nn.LayerNorm(embed_dim * 2)

    def forward(self, f_l, f_v, f_a, f_c):
        features = [f_l, f_v, f_a, f_c]
        batch = f_l.size(0)

        # 直接门控: 单层线性投影 + softmax (替代原 quality_net → gate_net 链)
        scores = torch.cat([self.gate_proj(f) for f in features], dim=-1)  # [batch, 4]
        gates = F.softmax(scores, dim=-1)

        # 门控加权
        gated_features = [gates[:, i:i+1] * f for i, f in enumerate(features)]

        # 自注意力融合
        gated_seq = torch.stack(gated_features, dim=1)  # [batch, 4, embed_dim]
        output_real, _ = self.causal_attn(gated_seq, gated_seq, gated_seq)
        output_real = output_real.mean(dim=1)

        # 反事实推理: 将所有模态的反事实序列batch为一次MHA调用
        # 构建 [batch*4, 4, dim] 的批量输入，替代原来的4次串行调用
        cf_seqs = []
        for i in range(self.num_modals):
            cf_features = [gates[:, j:j+1] * (features[j] if j != i else torch.zeros_like(features[j])) for j in range(self.num_modals)]
            cf_seqs.append(torch.stack(cf_features, dim=1))
        cf_batch = torch.cat(cf_seqs, dim=0)  # [batch*4, 4, dim]
        outputs_cf, _ = self.causal_attn(cf_batch, cf_batch, cf_batch)  # 单次调用替代4次
        outputs_cf = outputs_cf.mean(dim=1).view(self.num_modals, batch, self.embed_dim)  # [4, batch, dim]
        causal_effect = self.causal_proj((output_real.unsqueeze(0) - outputs_cf).mean(dim=0))

        # 最终融合
        fused = self.fusion_proj(torch.cat(gated_features, dim=-1))
        fused = self.fusion_ln(fused + causal_effect)

        return fused, gates


class ModalityQualityFusionModule(nn.Module):
    """Sample-level modality quality fusion."""

    def __init__(
        self,
        embed_dim,
        output_dim,
        hidden_dim=None,
        temperature=1.0,
        disagreement_scale=0.5,
        text_prior=0.1,
        dropout_prob=0.0,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.temperature = temperature
        self.disagreement_scale = disagreement_scale
        self.dropout_prob = dropout_prob

        self.quality_net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer(
            'quality_prior',
            torch.tensor([text_prior, 0.0, 0.0, 0.0], dtype=torch.float32),
        )
        self.out_proj = nn.Linear(embed_dim * 5, output_dim)
        self.out_ln = nn.LayerNorm(output_dim)

    def _apply_modality_dropout(self, scores):
        if not self.training or self.dropout_prob <= 0:
            return scores

        keep_mask = torch.rand_like(scores) > self.dropout_prob
        if not keep_mask.any(dim=1).all():
            fallback = torch.zeros_like(keep_mask)
            fallback[:, 0] = True
            keep_mask = torch.where(keep_mask.any(dim=1, keepdim=True), keep_mask, fallback)
        return scores.masked_fill(~keep_mask, -1e4)

    def forward(self, f_l, f_v, f_a, f_c, logits=None):
        features = [f_l, f_v, f_a, f_c]
        scores = torch.cat([self.quality_net(feature) for feature in features], dim=-1)
        scores = scores + self.quality_prior.to(scores.device).unsqueeze(0)

        if logits is not None and self.disagreement_scale > 0:
            logit_stack = torch.cat(logits, dim=-1).detach()
            center = logit_stack.mean(dim=-1, keepdim=True)
            disagreement = torch.abs(logit_stack - center)
            scores = scores - self.disagreement_scale * disagreement

        scores = self._apply_modality_dropout(scores)
        weights = F.softmax(scores / max(self.temperature, 1e-6), dim=-1)

        stacked = torch.stack(features, dim=1)
        weighted = stacked * weights.unsqueeze(-1)
        weighted_sum = weighted.sum(dim=1)
        fused = torch.cat([weighted.reshape(weighted.size(0), -1), weighted_sum], dim=-1)
        fused = self.out_ln(self.out_proj(fused))

        return fused, weights, scores


class TextVisionComplementGateModule(nn.Module):
    """Use visual cues as a gated complement to the text-centered feature."""

    def __init__(self, embed_dim, hidden_dim=None, alpha=0.2):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.alpha = alpha
        self.complement = nn.Sequential(
            nn.LayerNorm(embed_dim * 4),
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.Tanh(),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(embed_dim * 4),
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.out_ln = nn.LayerNorm(embed_dim)

    def forward(self, text_feature, vision_feature):
        pair_feature = torch.cat(
            [
                text_feature,
                vision_feature,
                text_feature - vision_feature,
                text_feature * vision_feature,
            ],
            dim=-1,
        )
        gate = self.gate(pair_feature)
        complement = self.complement(pair_feature)
        output = self.out_ln(text_feature + self.alpha * gate * complement)
        return output, gate

# ========== DLF主模型 ==========

class DynamicDominantRoutingFusionModule(nn.Module):
    """Route fusion through the sample-level dominant modality."""

    def __init__(
        self,
        embed_dim,
        output_dim,
        hidden_dim=None,
        num_heads=5,
        temperature=0.7,
        text_prior=0.0,
        dropout=0.1,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.temperature = temperature
        self.dropout_prob = dropout
        self.modality_embed = nn.Parameter(torch.zeros(4, embed_dim))

        self.route_net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer(
            'route_prior',
            torch.tensor([text_prior, 0.0, 0.0, 0.0], dtype=torch.float32),
        )
        self.dom_to_aux_attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.aux_update_attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dom_ln = nn.LayerNorm(embed_dim)
        self.aux_ln = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim * 6, output_dim)
        self.out_ln = nn.LayerNorm(output_dim)

    def _apply_route_dropout(self, scores):
        if not self.training or self.dropout_prob <= 0:
            return scores

        keep_mask = torch.rand_like(scores) > self.dropout_prob
        if not keep_mask.any(dim=1).all():
            fallback = torch.ones_like(keep_mask)
            keep_mask = torch.where(keep_mask.any(dim=1, keepdim=True), keep_mask, fallback)
        return scores.masked_fill(~keep_mask, -1e4)

    def forward(self, f_l, f_v, f_a, f_c):
        features = torch.stack([f_l, f_v, f_a, f_c], dim=1)
        features = features + self.modality_embed.unsqueeze(0)

        scores = torch.cat(
            [self.route_net(features[:, idx]) for idx in range(features.size(1))],
            dim=-1,
        )
        scores = scores + self.route_prior.to(scores.device).unsqueeze(0)
        scores = self._apply_route_dropout(scores)
        route_weights = F.softmax(scores / max(self.temperature, 1e-6), dim=-1)

        dominant = (features * route_weights.unsqueeze(-1)).sum(dim=1)
        dominant_context, route_attention = self.dom_to_aux_attn(
            dominant.unsqueeze(1),
            features,
            features,
            need_weights=True,
        )
        dominant = self.dom_ln(dominant + dominant_context.squeeze(1))

        cascade_memory = torch.cat([dominant.unsqueeze(1), features], dim=1)
        aux_context, _ = self.aux_update_attn(features, cascade_memory, cascade_memory)
        refined_features = self.aux_ln(features + aux_context)
        weighted_refined = (refined_features * route_weights.unsqueeze(-1)).sum(dim=1)

        fused = torch.cat(
            [
                refined_features.reshape(refined_features.size(0), -1),
                dominant,
                weighted_refined,
            ],
            dim=-1,
        )
        fused = self.out_ln(self.out_proj(fused))
        return fused, route_weights, scores, route_attention


class DynamicModalityGraphFusionModule(nn.Module):
    """Build a sample-specific modality graph and read out a fusion feature."""

    def __init__(
        self,
        embed_dim,
        output_dim,
        hidden_dim=None,
        num_layers=2,
        dropout=0.1,
        disagreement_scale=0.3,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.num_nodes = 4
        self.num_layers = num_layers
        self.disagreement_scale = disagreement_scale
        self.node_embed = nn.Parameter(torch.zeros(self.num_nodes, embed_dim))
        edge_dim = embed_dim * 4 + 1

        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(edge_dim),
            nn.Linear(edge_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.message_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim),
                    nn.Linear(embed_dim, embed_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(num_layers)
            ]
        )
        self.update_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim * 2),
                    nn.Linear(embed_dim * 2, embed_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(num_layers)
            ]
        )
        self.node_ln = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_layers)])
        self.readout_gate = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.out_proj = nn.Linear(embed_dim * 5, output_dim)
        self.out_ln = nn.LayerNorm(output_dim)

    def _edge_logits(self, nodes, logits=None):
        batch, num_nodes, embed_dim = nodes.size()
        src = nodes.unsqueeze(1).expand(batch, num_nodes, num_nodes, embed_dim)
        dst = nodes.unsqueeze(2).expand(batch, num_nodes, num_nodes, embed_dim)

        if logits is None:
            disagreement = nodes.new_zeros(batch, num_nodes, num_nodes, 1)
        else:
            logit_stack = torch.cat(logits, dim=-1).detach()
            disagreement = torch.abs(
                logit_stack.unsqueeze(1) - logit_stack.unsqueeze(2)
            ).unsqueeze(-1)

        edge_feature = torch.cat(
            [dst, src, torch.abs(dst - src), dst * src, disagreement],
            dim=-1,
        )
        edge_scores = self.edge_mlp(edge_feature).squeeze(-1)
        if self.disagreement_scale > 0:
            edge_scores = edge_scores - self.disagreement_scale * disagreement.squeeze(-1)

        eye = torch.eye(num_nodes, dtype=torch.bool, device=nodes.device).unsqueeze(0)
        return edge_scores.masked_fill(eye, -1e4)

    def forward(self, f_l, f_v, f_a, f_c, logits=None):
        nodes = torch.stack([f_l, f_v, f_a, f_c], dim=1)
        nodes = nodes + self.node_embed.unsqueeze(0)
        edge_scores = self._edge_logits(nodes, logits)
        edge_weights = F.softmax(edge_scores, dim=-1)

        for layer_idx in range(self.num_layers):
            messages = self.message_proj[layer_idx](nodes)
            aggregated = torch.matmul(edge_weights, messages)
            update_input = torch.cat([nodes, aggregated], dim=-1)
            update = self.update_proj[layer_idx](update_input)
            nodes = self.node_ln[layer_idx](nodes + update)
            if layer_idx + 1 < self.num_layers:
                edge_scores = self._edge_logits(nodes, logits)
                edge_weights = F.softmax(edge_scores, dim=-1)

        readout_scores = self.readout_gate(nodes).squeeze(-1)
        readout_weights = F.softmax(readout_scores, dim=-1)
        graph_readout = (nodes * readout_weights.unsqueeze(-1)).sum(dim=1)
        fused = torch.cat([nodes.reshape(nodes.size(0), -1), graph_readout], dim=-1)
        fused = self.out_ln(self.out_proj(fused))
        return fused, edge_weights, readout_weights, edge_scores


class AffectiveSemanticTokenFusionModule(nn.Module):
    """Text-guided affective tokens for nonverbal semantic fusion."""

    def __init__(
        self,
        embed_dim,
        output_dim,
        num_tokens=4,
        num_heads=5,
        hidden_dim=None,
        dropout=0.1,
        residual_alpha=0.8,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.num_tokens = num_tokens
        self.residual_alpha = residual_alpha
        self.affective_tokens = nn.Parameter(torch.empty(num_tokens, embed_dim))
        self.nonverbal_embed = nn.Parameter(torch.zeros(3, embed_dim))

        self.condition_proj = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_tokens * embed_dim),
        )
        self.token_to_nonverbal = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.text_to_token = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.token_ln = nn.LayerNorm(embed_dim)
        self.text_ln = nn.LayerNorm(embed_dim)
        self.readout_gate = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.affect_gate = nn.Sequential(
            nn.LayerNorm(embed_dim * 4),
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Linear(embed_dim * 6, output_dim)
        self.out_ln = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.affective_tokens, mean=0.0, std=0.02)

    def forward(self, f_l, f_v, f_a, f_c):
        batch = f_l.size(0)
        nonverbal_memory = torch.stack([f_v, f_a, f_c], dim=1)
        nonverbal_memory = nonverbal_memory + self.nonverbal_embed.unsqueeze(0)

        condition = torch.cat([f_l, f_c], dim=-1)
        conditioned_tokens = self.condition_proj(condition)
        conditioned_tokens = conditioned_tokens.view(batch, self.num_tokens, -1)
        tokens = self.affective_tokens.unsqueeze(0) + conditioned_tokens

        token_context, token_attention = self.token_to_nonverbal(
            tokens,
            nonverbal_memory,
            nonverbal_memory,
            need_weights=True,
        )
        tokens = self.token_ln(tokens + self.dropout(token_context))

        text_context, text_attention = self.text_to_token(
            f_l.unsqueeze(1),
            tokens,
            tokens,
            need_weights=True,
        )
        text_context = text_context.squeeze(1)

        token_scores = self.readout_gate(tokens).squeeze(-1)
        token_weights = F.softmax(token_scores, dim=-1)
        affect_readout = (tokens * token_weights.unsqueeze(-1)).sum(dim=1)

        gate_input = torch.cat(
            [
                f_l,
                text_context,
                torch.abs(f_l - text_context),
                f_l * text_context,
            ],
            dim=-1,
        )
        affect_gate = self.affect_gate(gate_input)
        affect_anchor = self.text_ln(
            f_l + self.residual_alpha * affect_gate * text_context
        )

        fused = torch.cat(
            [f_l, f_v, f_a, f_c, affect_readout, affect_anchor],
            dim=-1,
        )
        fused = self.out_ln(self.out_proj(fused))
        return fused, token_weights, affect_gate, token_attention, text_attention


class TwoStageDenoiseComplementModule(nn.Module):
    """Early denoising and text-guided complementation for sequence features."""

    def __init__(
        self,
        embed_dim,
        num_heads=5,
        hidden_dim=None,
        dropout=0.1,
        denoise_alpha=0.5,
        complement_alpha=0.5,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.denoise_alpha = denoise_alpha
        self.complement_alpha = complement_alpha
        self.denoisers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
                    nn.Conv1d(embed_dim, embed_dim, kernel_size=1),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv1d(embed_dim, embed_dim, kernel_size=1),
                )
                for _ in range(6)
            ]
        )
        self.feature_ln = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(6)])
        self.quality_net = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim * 2),
                    nn.Linear(embed_dim * 2, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                    nn.Sigmoid(),
                )
                for _ in range(3)
            ]
        )
        self.s_text_to_v = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.s_text_to_a = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.c_text_to_v = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.c_text_to_a = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.complement_gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim * 4),
                    nn.Linear(embed_dim * 4, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, embed_dim),
                    nn.Sigmoid(),
                )
                for _ in range(4)
            ]
        )
        self.output_ln = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(4)])
        self.dropout = nn.Dropout(dropout)

    def _pool(self, feature):
        return feature.mean(dim=-1)

    def _denoise(self, feature, block_idx, quality):
        residual = self.denoisers[block_idx](feature)
        strength = (1.0 - quality).unsqueeze(-1)
        updated = feature + self.denoise_alpha * strength * residual
        updated = updated.transpose(1, 2)
        updated = self.feature_ln[block_idx](updated)
        return updated.transpose(1, 2)

    def _quality(self, specific, common, idx):
        pooled = torch.cat([self._pool(specific), self._pool(common)], dim=-1)
        return self.quality_net[idx](pooled)

    def _complement(self, target, memory, attention, gate_idx, quality):
        target_seq = target.transpose(1, 2)
        memory_seq = memory.transpose(1, 2)
        context, attn = attention(target_seq, memory_seq, memory_seq, need_weights=True)

        target_pool = target_seq.mean(dim=1)
        context_pool = context.mean(dim=1)
        gate_feature = torch.cat(
            [
                target_pool,
                context_pool,
                torch.abs(target_pool - context_pool),
                target_pool * context_pool,
            ],
            dim=-1,
        )
        gate = self.complement_gates[gate_idx](gate_feature)
        strength = (1.0 - quality).clamp(0.0, 1.0)
        updated = target_seq + self.complement_alpha * strength.unsqueeze(1) * gate.unsqueeze(1) * context
        updated = self.output_ln[gate_idx](updated)
        return updated.transpose(1, 2), gate, attn

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        quality_l = self._quality(s_l, c_l, 0)
        quality_v = self._quality(s_v, c_v, 1)
        quality_a = self._quality(s_a, c_a, 2)

        s_l_d = self._denoise(s_l, 0, quality_l)
        s_v_d = self._denoise(s_v, 1, quality_v)
        s_a_d = self._denoise(s_a, 2, quality_a)
        c_l_d = self._denoise(c_l, 3, quality_l)
        c_v_d = self._denoise(c_v, 4, quality_v)
        c_a_d = self._denoise(c_a, 5, quality_a)

        s_v_o, s_v_gate, s_v_attn = self._complement(
            s_v_d,
            s_l_d,
            self.s_text_to_v,
            0,
            quality_v,
        )
        s_a_o, s_a_gate, s_a_attn = self._complement(
            s_a_d,
            s_l_d,
            self.s_text_to_a,
            1,
            quality_a,
        )
        c_v_o, c_v_gate, c_v_attn = self._complement(
            c_v_d,
            c_l_d,
            self.c_text_to_v,
            2,
            quality_v,
        )
        c_a_o, c_a_gate, c_a_attn = self._complement(
            c_a_d,
            c_l_d,
            self.c_text_to_a,
            3,
            quality_a,
        )

        quality = torch.cat([quality_l, quality_v, quality_a], dim=-1)
        gates = torch.stack([s_v_gate, s_a_gate, c_v_gate, c_a_gate], dim=1)
        return (
            s_l_d,
            s_v_o,
            s_a_o,
            c_l_d,
            c_v_o,
            c_a_o,
            quality,
            gates,
            {
                's_v': s_v_attn,
                's_a': s_a_attn,
                'c_v': c_v_attn,
                'c_a': c_a_attn,
            },
        )


class CoreLanguageGuidedInteractionModule(nn.Module):
    """Replace LFA with language-guided core cross-modal interaction."""

    def __init__(
        self,
        embed_dim,
        num_heads=5,
        hidden_dim=None,
        dropout=0.1,
        text_alpha=0.5,
        nonverbal_alpha=0.8,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.text_alpha = text_alpha
        self.nonverbal_alpha = nonverbal_alpha

        self.language_self_attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.text_to_audio = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.text_to_vision = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.text_to_nonverbal = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.branch_ln = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(4)])
        self.branch_ffn = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim),
                    nn.Linear(embed_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, embed_dim),
                    nn.Dropout(dropout),
                )
                for _ in range(3)
            ]
        )
        self.relevance_gate = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim * 4),
                    nn.Linear(embed_dim * 4, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, embed_dim),
                    nn.Sigmoid(),
                )
                for _ in range(2)
            ]
        )
        self.text_gate = nn.Sequential(
            nn.LayerNorm(embed_dim * 4),
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)

    def _seq_to_batch(self, feature):
        return feature.transpose(0, 1)

    def _batch_to_seq(self, feature):
        return feature.transpose(0, 1)

    def _pair_feature(self, left, right):
        return torch.cat([left, right, torch.abs(left - right), left * right], dim=-1)

    def _refine_branch(self, branch, idx):
        return self.branch_ln[idx](branch + self.branch_ffn[idx](branch))

    def forward(self, s_l, s_v, s_a):
        l_seq = self._seq_to_batch(s_l)
        v_seq = self._seq_to_batch(s_v)
        a_seq = self._seq_to_batch(s_a)

        l_self, l_self_attn = self.language_self_attn(
            l_seq,
            l_seq,
            l_seq,
            need_weights=True,
        )
        l_anchor = self.branch_ln[0](l_seq + self.dropout(l_self))
        l_summary = l_anchor.mean(dim=1)

        a_summary = a_seq.mean(dim=1)
        v_summary = v_seq.mean(dim=1)
        a_gate = self.relevance_gate[0](self._pair_feature(l_summary, a_summary))
        v_gate = self.relevance_gate[1](self._pair_feature(l_summary, v_summary))

        a_context, a_attn = self.text_to_audio(
            l_anchor,
            a_seq,
            a_seq,
            need_weights=True,
        )
        v_context, v_attn = self.text_to_vision(
            l_anchor,
            v_seq,
            v_seq,
            need_weights=True,
        )

        a_branch = l_anchor + self.nonverbal_alpha * a_gate.unsqueeze(1) * self.dropout(a_context)
        v_branch = l_anchor + self.nonverbal_alpha * v_gate.unsqueeze(1) * self.dropout(v_context)
        a_branch = self._refine_branch(a_branch, 1)
        v_branch = self._refine_branch(v_branch, 2)

        nonverbal_memory = torch.cat([a_context, v_context], dim=1)
        nv_summary = nonverbal_memory.mean(dim=1)
        l_gate = self.text_gate(self._pair_feature(l_summary, nv_summary))
        l_context, l_nv_attn = self.text_to_nonverbal(
            l_anchor,
            nonverbal_memory,
            nonverbal_memory,
            need_weights=True,
        )
        l_branch = l_anchor + self.text_alpha * l_gate.unsqueeze(1) * self.dropout(l_context)
        l_branch = self._refine_branch(l_branch, 0)

        gates = torch.stack([l_gate, v_gate, a_gate], dim=1)
        attentions = {
            'language_self': l_self_attn,
            'text_to_audio': a_attn,
            'text_to_vision': v_attn,
            'text_to_nonverbal': l_nv_attn,
        }
        return (
            self._batch_to_seq(l_branch)[-1],
            self._batch_to_seq(v_branch)[-1],
            self._batch_to_seq(a_branch)[-1],
            gates,
            attentions,
        )


class DLF(nn.Module):
    def __init__(self, args):
        super(DLF, self).__init__()
        if args.use_bert:
            self.text_model = BertTextEncoder(use_finetune=args.use_finetune, transformers=args.transformers,
                                              pretrained=args.pretrained)
        self.use_bert = args.use_bert
        dst_feature_dims, nheads = args.dst_feature_dim_nheads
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
        self.layers = args.nlevels
        self.attn_dropout = args.attn_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.output_dropout = args.output_dropout
        self.text_dropout = args.text_dropout
        self.attn_mask = args.attn_mask
        combined_dim_low = self.d_a
        combined_dim_high = self.d_a
        combined_dim = (self.d_l + self.d_a + self.d_v ) + self.d_l * 3

        output_dim = 1

        # ========== CG-MI-Fusion模块开关 (消融实验控制) ==========
        self.use_cg_mi_fusion = getattr(args, 'use_cg_mi_fusion', False)
        self.use_mi_constraint = getattr(args, 'use_mi_constraint', True) if self.use_cg_mi_fusion else False
        self.use_token_alignment = getattr(args, 'use_token_alignment', True) if self.use_cg_mi_fusion else False
        self.use_causal_gate_fusion = getattr(args, 'use_causal_gate_fusion', True) if self.use_cg_mi_fusion else False
        self.mi_loss_weight = getattr(args, 'mi_loss_weight', 0.05)
        self.use_dynamic_quality_fusion = getattr(args, 'use_dynamic_quality_fusion', False)
        self.dqf_use_logit_disagreement = getattr(args, 'dqf_use_logit_disagreement', True)
        self.dqf_residual_alpha = getattr(args, 'dqf_residual_alpha', 1.0)
        self.use_text_vision_complement_gate = getattr(args, 'use_text_vision_complement_gate', False)
        self.use_dynamic_dominant_routing_fusion = getattr(
            args,
            'use_dynamic_dominant_routing_fusion',
            False,
        )
        self.use_dynamic_modality_graph_fusion = getattr(
            args,
            'use_dynamic_modality_graph_fusion',
            False,
        )
        self.use_affective_semantic_token_fusion = getattr(
            args,
            'use_affective_semantic_token_fusion',
            False,
        )
        self.use_two_stage_denoise_complement = getattr(
            args,
            'use_two_stage_denoise_complement',
            False,
        )
        self.use_core_lfa_upgrade = getattr(args, 'use_core_lfa_upgrade', False)

        # 1. Temporal convolutional layers for initial feature
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)

        # 2. Modality-specific encoder
        self.encoder_s_l = self.get_network(self_type='l', layers = self.layers)       
        self.encoder_s_v = self.get_network(self_type='v', layers = self.layers)
        self.encoder_s_a = self.get_network(self_type='a', layers = self.layers)

        #   Modality-shared encoder 
        self.encoder_c = self.get_network(self_type='l', layers = self.layers)        
        

        # 3. Decoder for reconstruct three modalities
        self.decoder_l = nn.Conv1d(self.d_l * 2, self.d_l, kernel_size=1, padding=0, bias=False)     
        self.decoder_v = nn.Conv1d(self.d_v * 2, self.d_v, kernel_size=1, padding=0, bias=False)
        self.decoder_a = nn.Conv1d(self.d_a * 2, self.d_a, kernel_size=1, padding=0, bias=False)

        # for align c_l, c_v, c_a (proj_cosine已删除：冗余模块从未使用)
        self.align_c_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.align_c_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.align_c_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        self.self_attentions_c_l = self.get_network(self_type='l')
        self.self_attentions_c_v = self.get_network(self_type='v')
        self.self_attentions_c_a = self.get_network(self_type='a')

        self.proj1_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.proj2_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.out_layer_c = nn.Linear(self.d_l * 3, output_dim)


        # 4 Multimodal Crossmodal Attentions (删除冗余: trans_a_with/v_with从未使用)
        self.trans_l_with_a = self.get_network(self_type='la', layers = self.layers)
        self.trans_l_with_v = self.get_network(self_type='lv', layers = self.layers)
        self.trans_l_mem = self.get_network(self_type='l_mem', layers=self.layers)
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=3)
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=3)


        # 5. fc layers for shared features
        self.proj1_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.proj2_l_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1))
        self.out_layer_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), output_dim)
        self.proj1_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.proj2_v_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1))
        self.out_layer_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), output_dim)
        self.proj1_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)
        self.proj2_a_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1))
        self.out_layer_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), output_dim)

        
        # 6. fc layers for specific features
        self.proj1_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_l_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_l_high = nn.Linear(combined_dim_high, output_dim)
        self.proj1_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_v_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_v_high = nn.Linear(combined_dim_high, output_dim)
        self.proj1_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_a_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_a_high = nn.Linear(combined_dim_high, output_dim)
        
        # 7. project for fusion
        self.projector_l = nn.Linear(self.d_l, self.d_l)
        self.projector_v = nn.Linear(self.d_v, self.d_v)
        self.projector_a = nn.Linear(self.d_a, self.d_a)
        self.projector_c = nn.Linear(3 * self.d_l, 3 * self.d_l)
        self.projector_ln_l = nn.LayerNorm(self.d_l)  # 新增：替代sigmoid
        self.projector_ln_v = nn.LayerNorm(self.d_v)
        self.projector_ln_a = nn.LayerNorm(self.d_a)
        self.projector_ln_c = nn.LayerNorm(3 * self.d_l)
        
        # 8. final project
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.layer_norm_final = nn.LayerNorm(combined_dim)  # 新增：稳定融合层训练
        self.out_layer = nn.Linear(combined_dim, output_dim)

        # ========== CG-MI-Fusion新模块初始化 (条件初始化) ==========
        if self.use_cg_mi_fusion:
            # MI解耦增强模块
            if self.use_mi_constraint:
                mi_estimator_dim = getattr(args, 'mi_estimator_dim', 128)
                self.mi_constraint = MIConstraintModule(self.d_l, mi_estimator_dim)

            # Token级对齐模块
            if self.use_token_alignment:
                token_align_heads = getattr(args, 'token_align_heads', 5)
                self.token_alignment = TokenAlignmentModule(self.d_l, token_align_heads)

            # 因果门控融合模块
            if self.use_causal_gate_fusion:
                self.causal_gate_fusion = CausalGatedFusionModule(self.d_l)
                # c_proj维度对齐 (150 -> 50)
                self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)
                # 替换融合输出层维度
                self.cg_fusion_proj = nn.Linear(self.d_l * 2, combined_dim)

        if self.use_dynamic_quality_fusion:
            if not hasattr(self, 'projector_c_aligned'):
                self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)
            self.dynamic_quality_fusion = ModalityQualityFusionModule(
                embed_dim=self.d_l,
                output_dim=combined_dim,
                hidden_dim=getattr(args, 'dqf_hidden_dim', self.d_l),
                temperature=getattr(args, 'dqf_temperature', 1.0),
                disagreement_scale=getattr(args, 'dqf_disagreement_scale', 0.5),
                text_prior=getattr(args, 'dqf_text_prior', 0.1),
                dropout_prob=(
                    getattr(args, 'dqf_modality_dropout_prob', 0.0)
                    if getattr(args, 'dqf_modality_dropout', False)
                    else 0.0
                ),
            )

        if self.use_text_vision_complement_gate:
            self.text_vision_complement_gate = TextVisionComplementGateModule(
                embed_dim=self.d_l,
                hidden_dim=getattr(args, 'tv_complement_hidden_dim', self.d_l),
                alpha=getattr(args, 'tv_complement_alpha', 0.2),
            )

        if self.use_dynamic_dominant_routing_fusion:
            if not hasattr(self, 'projector_c_aligned'):
                self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)
            self.dynamic_dominant_routing_fusion = DynamicDominantRoutingFusionModule(
                embed_dim=self.d_l,
                output_dim=combined_dim,
                hidden_dim=getattr(args, 'ddrf_hidden_dim', self.d_l),
                num_heads=getattr(args, 'ddrf_num_heads', self.num_heads),
                temperature=getattr(args, 'ddrf_temperature', 0.7),
                text_prior=getattr(args, 'ddrf_text_prior', 0.0),
                dropout=getattr(args, 'ddrf_dropout', 0.1),
            )

        if self.use_dynamic_modality_graph_fusion:
            if not hasattr(self, 'projector_c_aligned'):
                self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)
            self.dynamic_modality_graph_fusion = DynamicModalityGraphFusionModule(
                embed_dim=self.d_l,
                output_dim=combined_dim,
                hidden_dim=getattr(args, 'dmgf_hidden_dim', self.d_l),
                num_layers=getattr(args, 'dmgf_num_layers', 2),
                dropout=getattr(args, 'dmgf_dropout', 0.1),
                disagreement_scale=getattr(args, 'dmgf_disagreement_scale', 0.3),
            )

        if self.use_affective_semantic_token_fusion:
            if not hasattr(self, 'projector_c_aligned'):
                self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)
            self.affective_semantic_token_fusion = AffectiveSemanticTokenFusionModule(
                embed_dim=self.d_l,
                output_dim=combined_dim,
                num_tokens=getattr(args, 'astf_num_tokens', 4),
                num_heads=getattr(args, 'astf_num_heads', self.num_heads),
                hidden_dim=getattr(args, 'astf_hidden_dim', self.d_l),
                dropout=getattr(args, 'astf_dropout', 0.1),
                residual_alpha=getattr(args, 'astf_residual_alpha', 0.8),
            )

        if self.use_two_stage_denoise_complement:
            self.two_stage_denoise_complement = TwoStageDenoiseComplementModule(
                embed_dim=self.d_l,
                num_heads=getattr(args, 'tdc_num_heads', self.num_heads),
                hidden_dim=getattr(args, 'tdc_hidden_dim', self.d_l),
                dropout=getattr(args, 'tdc_dropout', 0.1),
                denoise_alpha=getattr(args, 'tdc_denoise_alpha', 0.5),
                complement_alpha=getattr(args, 'tdc_complement_alpha', 0.5),
            )

        if self.use_core_lfa_upgrade:
            self.core_lfa_upgrade = CoreLanguageGuidedInteractionModule(
                embed_dim=self.d_l,
                num_heads=getattr(args, 'clfa_num_heads', self.num_heads),
                hidden_dim=getattr(args, 'clfa_hidden_dim', self.d_l),
                dropout=getattr(args, 'clfa_dropout', 0.1),
                text_alpha=getattr(args, 'clfa_text_alpha', 0.5),
                nonverbal_alpha=getattr(args, 'clfa_nonverbal_alpha', 0.8),
            )
        
    def get_network(self, self_type='l', layers=-1):
        if self_type in ['l', 'al', 'vl']:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ['a', 'la', 'va']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'lv', 'av']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v        
        elif self_type == 'l_mem':
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type == 'a_mem':
            embed_dim, attn_dropout = self.d_a, self.attn_dropout
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = self.d_v, self.attn_dropout
        else:
            raise ValueError("Unknown network type")

        return TransformerEncoder(embed_dim=embed_dim,
                                  num_heads=self.num_heads,
                                  layers=max(self.layers, layers),
                                  attn_dropout=attn_dropout,
                                  relu_dropout=self.relu_dropout,
                                  res_dropout=self.res_dropout,
                                  embed_dropout=self.embed_dropout,
                                  attn_mask=self.attn_mask)


    def forward(self, text, audio, video):
        #extraction
        if self.use_bert:
            text = self.text_model(text)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training) 
        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)
        

        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l) 
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a) 
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)
        
        proj_x_l = proj_x_l.permute(2, 0, 1)   
        proj_x_v = proj_x_v .permute(2, 0, 1)  
        proj_x_a = proj_x_a.permute(2, 0, 1)

        #disentanglement
        s_l = self.encoder_s_l(proj_x_l)    
        s_v = self.encoder_s_v(proj_x_v)
        s_a = self.encoder_s_a(proj_x_a)

        c_l = self.encoder_c(proj_x_l)
        c_v = self.encoder_c(proj_x_v)
        c_a = self.encoder_c(proj_x_a)


        s_l = s_l.permute(1, 2, 0)   
        s_v = s_v.permute(1, 2, 0)
        s_a = s_a.permute(1, 2, 0)

        c_l = c_l.permute(1, 2, 0)
        c_v = c_v.permute(1, 2, 0)
        c_a = c_a.permute(1, 2, 0)
        tdc_quality = None
        tdc_gates = None
        tdc_attentions = None

        if self.use_two_stage_denoise_complement:
            (
                s_l,
                s_v,
                s_a,
                c_l,
                c_v,
                c_a,
                tdc_quality,
                tdc_gates,
                tdc_attentions,
            ) = self.two_stage_denoise_complement(s_l, s_v, s_a, c_l, c_v, c_a)

        c_list = [c_l, c_v, c_a]


        c_l_sim = self.align_c_l(c_l.contiguous().view(x_l.size(0), -1))
        c_v_sim = self.align_c_v(c_v.contiguous().view(x_l.size(0), -1))
        c_a_sim = self.align_c_a(c_a.contiguous().view(x_l.size(0), -1))
        
        recon_l = self.decoder_l(torch.cat([s_l, c_list[0]], dim=1))
        recon_v = self.decoder_v(torch.cat([s_v, c_list[1]], dim=1))
        recon_a = self.decoder_a(torch.cat([s_a, c_list[2]], dim=1))

        recon_l = recon_l.permute(2, 0, 1)  
        recon_v = recon_v.permute(2, 0, 1)   
        recon_a = recon_a.permute(2, 0, 1)

        s_l_r = self.encoder_s_l(recon_l).permute(1, 2, 0)                                                                                             
        s_v_r = self.encoder_s_v(recon_v).permute(1, 2, 0)
        s_a_r = self.encoder_s_a(recon_a).permute(1, 2, 0)
        
        s_l = s_l.permute(2, 0, 1)  
        s_v = s_v.permute(2, 0, 1)   
        s_a = s_a.permute(2, 0, 1)

        c_l = c_l.permute(2, 0, 1)
        c_v = c_v.permute(2, 0, 1)
        c_a = c_a.permute(2, 0, 1)
       
       #enhancement
        hs_l_low = c_l.transpose(0, 1).contiguous().view(x_l.size(0), -1)  
        repr_l_low = self.proj1_l_low(hs_l_low)                            
        hs_proj_l_low = self.proj2_l_low(
            F.dropout(F.relu(repr_l_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_low += hs_l_low         
        logits_l_low = self.out_layer_l_low(hs_proj_l_low)

        hs_v_low = c_v.transpose(0, 1).contiguous().view(x_v.size(0), -1)
        repr_v_low = self.proj1_v_low(hs_v_low)
        hs_proj_v_low = self.proj2_v_low(
            F.dropout(F.relu(repr_v_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_low += hs_v_low
        logits_v_low = self.out_layer_v_low(hs_proj_v_low)

        hs_a_low = c_a.transpose(0, 1).contiguous().view(x_a.size(0), -1)
        repr_a_low = self.proj1_a_low(hs_a_low)
        hs_proj_a_low = self.proj2_a_low(
            F.dropout(F.relu(repr_a_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_a_low += hs_a_low
        logits_a_low = self.out_layer_a_low(hs_proj_a_low)

        
        c_l_att = self.self_attentions_c_l(c_l)  
        if type(c_l_att) == tuple:
            c_l_att = c_l_att[0]
        c_l_att = c_l_att[-1]

        c_v_att = self.self_attentions_c_v(c_v)
        if type(c_v_att) == tuple:
            c_v_att = c_v_att[0]
        c_v_att = c_v_att[-1]

        c_a_att = self.self_attentions_c_a(c_a)
        if type(c_a_att) == tuple:
            c_a_att = c_a_att[0]
        c_a_att = c_a_att[-1]

        c_fusion = torch.cat([c_l_att, c_v_att, c_a_att], dim=1)   

        c_proj = self.proj2_c(
            F.dropout(F.relu(self.proj1_c(c_fusion), inplace=True), p=self.output_dropout,
                      training=self.training))
        c_proj += c_fusion                       
        logits_c = self.out_layer_c(c_proj)     
        
        core_lfa_gates = None
        core_lfa_attentions = None
        if self.use_core_lfa_upgrade:
            (
                last_h_l,
                last_h_v,
                last_h_a,
                core_lfa_gates,
                core_lfa_attentions,
            ) = self.core_lfa_upgrade(s_l, s_v, s_a)
        else:
            # LFA
            # L --> L
            h_ls = s_l
            h_ls = self.trans_l_mem(h_ls)
            if type(h_ls) == tuple:
                h_ls = h_ls[0]
            last_h_l = last_hs = h_ls[-1]

            # A --> L
            h_l_with_as = self.trans_l_with_a(s_l, s_a, s_a)
            h_as = h_l_with_as
            h_as = self.trans_a_mem(h_as)
            if type(h_as) == tuple:
                h_as = h_as[0]
            last_h_a = last_hs = h_as[-1]

            # V --> L
            h_l_with_vs = self.trans_l_with_v(s_l, s_v, s_v)
            h_vs = h_l_with_vs
            h_vs = self.trans_v_mem(h_vs)
            if type(h_vs) == tuple:
                h_vs = h_vs[0]
            last_h_v = last_hs = h_vs[-1]


        hs_proj_l_high = self.proj2_l_high(
            F.dropout(F.relu(self.proj1_l_high(last_h_l), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_high += last_h_l
        logits_l_high = self.out_layer_l_high(hs_proj_l_high)

        hs_proj_v_high = self.proj2_v_high(
            F.dropout(F.relu(self.proj1_v_high(last_h_v), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_high += last_h_v
        logits_v_high = self.out_layer_v_high(hs_proj_v_high)

        hs_proj_a_high = self.proj2_a_high(
            F.dropout(F.relu(self.proj1_a_high(last_h_a), inplace=True), p=self.output_dropout,
                      training=self.training))
        hs_proj_a_high += last_h_a
        logits_a_high = self.out_layer_a_high(hs_proj_a_high)
        fusion_h_l = hs_proj_l_high
        tv_complement_gate = None
        if self.use_text_vision_complement_gate:
            fusion_h_l, tv_complement_gate = self.text_vision_complement_gate(
                hs_proj_l_high, hs_proj_v_high
            )
        
        #fusion (改用LayerNorm替代sigmoid，避免梯度消失)
        last_h_l = self.projector_ln_l(self.projector_l(fusion_h_l))
        last_h_v = self.projector_ln_v(self.projector_v(hs_proj_v_high))
        last_h_a = self.projector_ln_a(self.projector_a(hs_proj_a_high))
        c_fusion = self.projector_ln_c(self.projector_c(c_fusion))
        quality_weights = None
        quality_scores = None
        ddrf_weights = None
        ddrf_scores = None
        ddrf_attention = None
        dmgf_edges = None
        dmgf_readout = None
        dmgf_scores = None
        astf_token_weights = None
        astf_gate = None
        astf_token_attention = None
        astf_text_attention = None

        # ========== CG-MI-Fusion融合逻辑 ==========
        if self.use_cg_mi_fusion:
            # MI约束计算
            if self.use_mi_constraint:
                # 提取s和c的最后时间步特征用于MI计算
                s_l_last = s_l[-1]  # [batch, embed_dim]
                s_v_last = s_v[-1]
                s_a_last = s_a[-1]
                c_l_last = c_l[-1]
                c_v_last = c_v[-1]
                c_a_last = c_a[-1]
                mi_loss = self.mi_constraint(s_l_last, s_v_last, s_a_last, c_l_last, c_v_last, c_a_last)

            # Token级对齐 (增强s_l与s_v/s_a的对齐)
            if self.use_token_alignment:
                aligned_v, aligned_a = self.token_alignment(s_l, s_v, s_a)
                # 提高对齐特征的贡献 0.1→0.3
                s_v = s_v + 0.3 * aligned_v
                s_a = s_a + 0.3 * aligned_a

            # 因果门控融合 (替换原concat融合)
            if self.use_causal_gate_fusion:
                # 需要将c_proj投影到统一维度 (150 -> 50)
                c_proj_aligned = self.projector_c_aligned(c_proj)
                fused, gates = self.causal_gate_fusion(
                    fusion_h_l, hs_proj_v_high, hs_proj_a_high, c_proj_aligned
                )
                last_hs = self.cg_fusion_proj(fused)
            else:
                # 回退到原DLF融合
                last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)
        else:
            # 完全回退到原DLF
            last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)   

        if self.use_dynamic_quality_fusion:
            base_last_hs = last_hs
            c_proj_aligned = self.projector_c_aligned(c_proj)
            quality_logits = (
                logits_l_high,
                logits_v_high,
                logits_a_high,
                logits_c,
            ) if self.dqf_use_logit_disagreement else None
            dqf_hs, quality_weights, quality_scores = self.dynamic_quality_fusion(
                fusion_h_l,
                hs_proj_v_high,
                hs_proj_a_high,
                c_proj_aligned,
                quality_logits,
            )
            residual_alpha = max(0.0, min(1.0, self.dqf_residual_alpha))
            last_hs = residual_alpha * dqf_hs + (1.0 - residual_alpha) * base_last_hs

        if self.use_dynamic_dominant_routing_fusion:
            c_proj_aligned = self.projector_c_aligned(c_proj)
            last_hs, ddrf_weights, ddrf_scores, ddrf_attention = (
                self.dynamic_dominant_routing_fusion(
                    fusion_h_l,
                    hs_proj_v_high,
                    hs_proj_a_high,
                    c_proj_aligned,
                )
            )

        if self.use_dynamic_modality_graph_fusion:
            c_proj_aligned = self.projector_c_aligned(c_proj)
            graph_logits = (
                logits_l_high,
                logits_v_high,
                logits_a_high,
                logits_c,
            )
            last_hs, dmgf_edges, dmgf_readout, dmgf_scores = (
                self.dynamic_modality_graph_fusion(
                    fusion_h_l,
                    hs_proj_v_high,
                    hs_proj_a_high,
                    c_proj_aligned,
                    graph_logits,
                )
            )

        if self.use_affective_semantic_token_fusion:
            c_proj_aligned = self.projector_c_aligned(c_proj)
            (
                last_hs,
                astf_token_weights,
                astf_gate,
                astf_token_attention,
                astf_text_attention,
            ) = self.affective_semantic_token_fusion(
                fusion_h_l,
                hs_proj_v_high,
                hs_proj_a_high,
                c_proj_aligned,
            )

        #prediction
        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs
        last_hs_proj = self.layer_norm_final(last_hs_proj)  # 新增：LayerNorm稳定训练

        output = self.out_layer(last_hs_proj)

        res = {
            'origin_l': proj_x_l,
            'origin_v': proj_x_v,
            'origin_a': proj_x_a,
            's_l': s_l,
            's_v': s_v,
            's_a': s_a,
            'c_l': c_l,
            'c_v': c_v,
            'c_a': c_a,
            's_l_r': s_l_r,
            's_v_r': s_v_r,
            's_a_r': s_a_r,
            'recon_l': recon_l,
            'recon_v': recon_v,
            'recon_a': recon_a,
            'c_l_sim': c_l_sim,
            'c_v_sim': c_v_sim,
            'c_a_sim': c_a_sim,
            'logits_l_hetero': logits_l_high,
            'logits_v_hetero': logits_v_high,
            'logits_a_hetero': logits_a_high,
            'logits_c': logits_c,
            'output_logit': output,
        }
        if quality_weights is not None:
            res['quality_weights'] = quality_weights
            res['quality_scores'] = quality_scores
        if tv_complement_gate is not None:
            res['tv_complement_gate'] = tv_complement_gate
        if ddrf_weights is not None:
            res['ddrf_weights'] = ddrf_weights
            res['ddrf_scores'] = ddrf_scores
            res['ddrf_attention'] = ddrf_attention
        if dmgf_edges is not None:
            res['dmgf_edges'] = dmgf_edges
            res['dmgf_readout'] = dmgf_readout
            res['dmgf_scores'] = dmgf_scores
        if astf_token_weights is not None:
            res['astf_token_weights'] = astf_token_weights
            res['astf_gate'] = astf_gate
            res['astf_token_attention'] = astf_token_attention
            res['astf_text_attention'] = astf_text_attention
        if tdc_quality is not None:
            res['tdc_quality'] = tdc_quality
            res['tdc_gates'] = tdc_gates
            res['tdc_attentions'] = tdc_attentions
        if core_lfa_gates is not None:
            res['core_lfa_gates'] = core_lfa_gates
            res['core_lfa_attentions'] = core_lfa_attentions
        return res
