import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder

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

    def forward(self, s_l, s_v, s_a, evidence_gates=None):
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

        if isinstance(evidence_gates, dict):
            modality_gates = evidence_gates.get('modality', None)
            if modality_gates is None:
                l_evidence_gate = a_evidence_gate = v_evidence_gate = 1.0
            else:
                l_evidence_gate = modality_gates[:, 0:1].unsqueeze(1)
                v_evidence_gate = modality_gates[:, 1:2].unsqueeze(1)
                a_evidence_gate = modality_gates[:, 2:3].unsqueeze(1)
            a_evidence_gate = evidence_gates.get('text_audio', a_evidence_gate).unsqueeze(1)
            v_evidence_gate = evidence_gates.get('text_vision', v_evidence_gate).unsqueeze(1)
            l_evidence_gate = evidence_gates.get('text_nonverbal', l_evidence_gate).unsqueeze(1)
        elif evidence_gates is None:
            l_evidence_gate = a_evidence_gate = v_evidence_gate = 1.0
        else:
            l_evidence_gate = evidence_gates[:, 0:1].unsqueeze(1)
            v_evidence_gate = evidence_gates[:, 1:2].unsqueeze(1)
            a_evidence_gate = evidence_gates[:, 2:3].unsqueeze(1)

        a_branch = l_anchor + self.nonverbal_alpha * a_evidence_gate * a_gate.unsqueeze(1) * self.dropout(a_context)
        v_branch = l_anchor + self.nonverbal_alpha * v_evidence_gate * v_gate.unsqueeze(1) * self.dropout(v_context)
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
        l_branch = l_anchor + self.text_alpha * l_evidence_gate * l_gate.unsqueeze(1) * self.dropout(l_context)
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


class EvidenceAwareFlowModule(nn.Module):
    """Use early evidence conflict to regulate DLF disentanglement and enhancement."""

    def __init__(
        self,
        embed_dim,
        hidden_dim=None,
        dropout=0.1,
        disentangle_gate_scale=0.15,
        enhance_gate_scale=0.25,
        language_prior=0.2,
        separation_margin=0.5,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.disentangle_gate_scale = disentangle_gate_scale
        self.enhance_gate_scale = enhance_gate_scale
        self.language_prior = language_prior
        self.separation_margin = separation_margin

        pair_dim = embed_dim * 4
        mod_dim = embed_dim * 2
        self.conflict_mlp = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.gate_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(mod_dim),
                    nn.Linear(mod_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 3),
                )
                for _ in range(3)
            ]
        )
        for mlp in self.gate_mlp:
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    def _summarize(self, s_m, c_m):
        return s_m.mean(dim=-1), c_m.mean(dim=-1)

    def _pair_feature(self, left, right):
        return torch.cat([left, right, torch.abs(left - right), left * right], dim=-1)

    def _distance_target(self, left, right):
        distance = torch.norm(left - right, dim=-1, keepdim=True)
        scale = torch.norm(left, dim=-1, keepdim=True) + torch.norm(right, dim=-1, keepdim=True) + 1e-8
        return torch.clamp(distance / scale, 0.0, 1.0).detach()

    def _feature_drift(self, adjusted, original):
        return torch.norm(adjusted - original, dim=(1, 2)) / (torch.norm(original, dim=(1, 2)) + 1e-8)

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        s_l_summary, c_l_summary = self._summarize(s_l, c_l)
        s_v_summary, c_v_summary = self._summarize(s_v, c_v)
        s_a_summary, c_a_summary = self._summarize(s_a, c_a)

        e_l = s_l_summary + c_l_summary
        e_v = s_v_summary + c_v_summary
        e_a = s_a_summary + c_a_summary

        conflict_la = self.conflict_mlp(self._pair_feature(e_l, e_a))
        conflict_lv = self.conflict_mlp(self._pair_feature(e_l, e_v))
        conflict_av = self.conflict_mlp(self._pair_feature(e_a, e_v))
        target_la = self._distance_target(e_l, e_a)
        target_lv = self._distance_target(e_l, e_v)
        target_av = self._distance_target(e_a, e_v)

        conflict_l = (conflict_la + conflict_lv) / 2.0
        conflict_v = (conflict_lv + conflict_av) / 2.0
        conflict_a = (conflict_la + conflict_av) / 2.0
        conflicts = [conflict_l, conflict_v, conflict_a]
        summaries = [
            torch.cat([s_l_summary, c_l_summary], dim=-1),
            torch.cat([s_v_summary, c_v_summary], dim=-1),
            torch.cat([s_a_summary, c_a_summary], dim=-1),
        ]

        shared_gates, specific_gates, enhance_gates = [], [], []
        for index, summary in enumerate(summaries):
            raw_shared, raw_specific, raw_enhance = self.gate_mlp[index](summary).chunk(3, dim=-1)
            centered_conflict = conflicts[index] - 0.5
            shared_gates.append(1.0 - self.disentangle_gate_scale * torch.tanh(raw_shared + centered_conflict))
            specific_gates.append(1.0 + self.disentangle_gate_scale * torch.tanh(raw_specific + centered_conflict))
            enhance_gates.append(1.0 + self.enhance_gate_scale * torch.tanh(raw_enhance + centered_conflict))

        enhance_gate = torch.cat(enhance_gates, dim=-1)
        language_bias = enhance_gate.new_tensor([self.language_prior, 0.0, 0.0]).view(1, 3)
        evidence_weights = F.softmax(enhance_gate + language_bias, dim=-1)
        evidence_entropy = -(evidence_weights * torch.log(evidence_weights + 1e-8)).sum(dim=-1)

        adjusted_s_l = s_l * specific_gates[0].unsqueeze(-1)
        adjusted_s_v = s_v * specific_gates[1].unsqueeze(-1)
        adjusted_s_a = s_a * specific_gates[2].unsqueeze(-1)
        adjusted_c_l = c_l * shared_gates[0].unsqueeze(-1)
        adjusted_c_v = c_v * shared_gates[1].unsqueeze(-1)
        adjusted_c_a = c_a * shared_gates[2].unsqueeze(-1)

        adjusted_s_l_summary = adjusted_s_l.mean(dim=-1)
        adjusted_s_v_summary = adjusted_s_v.mean(dim=-1)
        adjusted_s_a_summary = adjusted_s_a.mean(dim=-1)
        adjusted_c_l_summary = adjusted_c_l.mean(dim=-1)
        adjusted_c_v_summary = adjusted_c_v.mean(dim=-1)
        adjusted_c_a_summary = adjusted_c_a.mean(dim=-1)

        shared_la = F.mse_loss(adjusted_c_l_summary, adjusted_c_a_summary, reduction='none').mean(dim=-1, keepdim=True)
        shared_lv = F.mse_loss(adjusted_c_l_summary, adjusted_c_v_summary, reduction='none').mean(dim=-1, keepdim=True)
        shared_av = F.mse_loss(adjusted_c_a_summary, adjusted_c_v_summary, reduction='none').mean(dim=-1, keepdim=True)
        specific_la = torch.norm(adjusted_s_l_summary - adjusted_s_a_summary, dim=-1, keepdim=True)
        specific_lv = torch.norm(adjusted_s_l_summary - adjusted_s_v_summary, dim=-1, keepdim=True)
        specific_av = torch.norm(adjusted_s_a_summary - adjusted_s_v_summary, dim=-1, keepdim=True)
        shared_consistency = (
            (1.0 - conflict_la.detach()) * shared_la
            + (1.0 - conflict_lv.detach()) * shared_lv
            + (1.0 - conflict_av.detach()) * shared_av
        ) / 3.0
        specific_separation = (
            conflict_la.detach() * F.relu(self.separation_margin - specific_la)
            + conflict_lv.detach() * F.relu(self.separation_margin - specific_lv)
            + conflict_av.detach() * F.relu(self.separation_margin - specific_av)
        ) / 3.0

        stats = {
            'early_conflict_la': conflict_la,
            'early_conflict_lv': conflict_lv,
            'early_conflict_av': conflict_av,
            'early_conflict_target_la': target_la,
            'early_conflict_target_lv': target_lv,
            'early_conflict_target_av': target_av,
            'early_shared_gate_l': shared_gates[0],
            'early_shared_gate_v': shared_gates[1],
            'early_shared_gate_a': shared_gates[2],
            'early_specific_gate_l': specific_gates[0],
            'early_specific_gate_v': specific_gates[1],
            'early_specific_gate_a': specific_gates[2],
            'early_enhance_gate_l': enhance_gates[0],
            'early_enhance_gate_v': enhance_gates[1],
            'early_enhance_gate_a': enhance_gates[2],
            'early_evidence_weight_l': evidence_weights[:, 0:1],
            'early_evidence_weight_v': evidence_weights[:, 1:2],
            'early_evidence_weight_a': evidence_weights[:, 2:3],
            'early_evidence_entropy': evidence_entropy,
            'early_s_drift_l': self._feature_drift(adjusted_s_l, s_l),
            'early_s_drift_v': self._feature_drift(adjusted_s_v, s_v),
            'early_s_drift_a': self._feature_drift(adjusted_s_a, s_a),
            'early_c_drift_l': self._feature_drift(adjusted_c_l, c_l),
            'early_c_drift_v': self._feature_drift(adjusted_c_v, c_v),
            'early_c_drift_a': self._feature_drift(adjusted_c_a, c_a),
            'early_shared_consistency': shared_consistency,
            'early_specific_separation': specific_separation,
        }
        return adjusted_s_l, adjusted_s_v, adjusted_s_a, adjusted_c_l, adjusted_c_v, adjusted_c_a, enhance_gate, stats


class TextPriorEvidenceGraphModule(nn.Module):
    """Text-anchored modality graph for evidence-aware disentanglement and enhancement."""

    def __init__(
        self,
        embed_dim,
        hidden_dim=None,
        dropout=0.1,
        disentangle_gate_scale=0.12,
        enhance_gate_scale=0.2,
        language_prior=0.35,
        nontext_edge_scale=0.3,
        reliability_temperature=0.8,
        separation_margin=0.5,
        residual_scale=0.05,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.disentangle_gate_scale = disentangle_gate_scale
        self.enhance_gate_scale = enhance_gate_scale
        self.language_prior = language_prior
        self.nontext_edge_scale = nontext_edge_scale
        self.reliability_temperature = reliability_temperature
        self.separation_margin = separation_margin
        self.residual_scale = residual_scale

        pair_dim = embed_dim * 4 + 1
        self.node_encoder = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.message_mlp = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.gate_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim + 2),
                    nn.Linear(embed_dim + 2, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 3),
                )
                for _ in range(3)
            ]
        )
        self.shared_adapter = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim + 2),
                    nn.Linear(embed_dim + 2, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, embed_dim),
                )
                for _ in range(3)
            ]
        )
        self.specific_adapter = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embed_dim + 2),
                    nn.Linear(embed_dim + 2, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, embed_dim),
                )
                for _ in range(3)
            ]
        )
        for mlp in self.gate_mlp:
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)
        for mlp in list(self.shared_adapter) + list(self.specific_adapter):
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    def _summarize(self, s_m, c_m):
        return s_m.mean(dim=-1), c_m.mean(dim=-1)

    def _pair_feature(self, left, right):
        cosine = F.cosine_similarity(left, right, dim=-1, eps=1e-8).unsqueeze(-1)
        return torch.cat([left, right, torch.abs(left - right), left * right, cosine], dim=-1)

    def _distance_target(self, left, right):
        distance = torch.norm(left - right, dim=-1, keepdim=True)
        scale = torch.norm(left, dim=-1, keepdim=True) + torch.norm(right, dim=-1, keepdim=True) + 1e-8
        return torch.clamp(distance / scale, 0.0, 1.0).detach()

    def _feature_drift(self, adjusted, original):
        return torch.norm(adjusted - original, dim=(1, 2)) / (torch.norm(original, dim=(1, 2)) + 1e-8)

    def _edge(self, left, right):
        pair = self._pair_feature(left, right)
        raw_support, raw_conflict, raw_attention = self.edge_encoder(pair).chunk(3, dim=-1)
        support = torch.sigmoid(raw_support)
        conflict = torch.sigmoid(raw_conflict)
        relation = support - conflict
        message = self.message_mlp(pair)
        return support, conflict, relation, raw_attention, message

    def _two_message_update(self, node, left_message, right_message, left_score, right_score):
        weights = F.softmax(torch.cat([left_score, right_score], dim=-1), dim=-1)
        message = weights[:, 0:1] * left_message + weights[:, 1:2] * right_message
        return node + message

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        s_l_summary, c_l_summary = self._summarize(s_l, c_l)
        s_v_summary, c_v_summary = self._summarize(s_v, c_v)
        s_a_summary, c_a_summary = self._summarize(s_a, c_a)

        l_summary = torch.cat([s_l_summary, c_l_summary], dim=-1)
        v_summary = torch.cat([s_v_summary, c_v_summary], dim=-1)
        a_summary = torch.cat([s_a_summary, c_a_summary], dim=-1)
        h_l = self.node_encoder(l_summary)
        h_v = self.node_encoder(v_summary)
        h_a = self.node_encoder(a_summary)

        support_la, conflict_la, relation_la, attn_la, msg_la = self._edge(h_l, h_a)
        support_lv, conflict_lv, relation_lv, attn_lv, msg_lv = self._edge(h_l, h_v)
        support_av, conflict_av, relation_av, attn_av, msg_av = self._edge(h_a, h_v)

        target_la = self._distance_target(h_l, h_a)
        target_lv = self._distance_target(h_l, h_v)
        target_av = self._distance_target(h_a, h_v)

        text_edge_bias = h_l.new_tensor(self.language_prior).view(1, 1)
        nontext_edge_bias = h_l.new_tensor(self.nontext_edge_scale).view(1, 1)
        graph_l = self._two_message_update(
            h_l,
            msg_la,
            msg_lv,
            attn_la + relation_la + text_edge_bias,
            attn_lv + relation_lv + text_edge_bias,
        )
        graph_v = self._two_message_update(
            h_v,
            msg_lv,
            msg_av,
            attn_lv + relation_lv + text_edge_bias,
            attn_av + self.nontext_edge_scale * relation_av + nontext_edge_bias,
        )
        graph_a = self._two_message_update(
            h_a,
            msg_la,
            msg_av,
            attn_la + relation_la + text_edge_bias,
            attn_av + self.nontext_edge_scale * relation_av + nontext_edge_bias,
        )

        relation_l = (relation_la + relation_lv) / 2.0 + self.language_prior
        relation_v = relation_lv + self.nontext_edge_scale * relation_av
        relation_a = relation_la + self.nontext_edge_scale * relation_av
        relations = [relation_l, relation_v, relation_a]
        graph_nodes = [graph_l, graph_v, graph_a]

        reliability_scores = torch.cat([relation_l, relation_v, relation_a], dim=-1)
        language_bias = reliability_scores.new_tensor([self.language_prior, 0.0, 0.0]).view(1, 3)
        evidence_weights = F.softmax(
            (reliability_scores + language_bias) / max(self.reliability_temperature, 1e-6),
            dim=-1,
        )
        evidence_entropy = -(evidence_weights * torch.log(evidence_weights + 1e-8)).sum(dim=-1)
        edge_supports = torch.cat([support_la, support_lv, support_av], dim=-1)
        edge_conflicts = torch.cat([conflict_la, conflict_lv, conflict_av], dim=-1)
        edge_diversity = edge_supports.std(dim=-1, unbiased=False)

        shared_gates, specific_gates, enhance_gates = [], [], []
        shared_residuals, specific_residuals = [], []
        for index, graph_node in enumerate(graph_nodes):
            reliability = evidence_weights[:, index:index + 1]
            gate_input = torch.cat([graph_node, relations[index], reliability], dim=-1)
            raw_shared, raw_specific, raw_enhance = self.gate_mlp[index](gate_input).chunk(3, dim=-1)
            relation = relations[index]
            shared_gates.append(1.0 + self.disentangle_gate_scale * torch.tanh(raw_shared + relation))
            specific_gates.append(1.0 + self.disentangle_gate_scale * torch.tanh(raw_specific - relation))
            enhance_gates.append(1.0 + self.enhance_gate_scale * torch.tanh(raw_enhance + relation))
            shared_residuals.append(self.residual_scale * torch.tanh(self.shared_adapter[index](gate_input)))
            specific_residuals.append(self.residual_scale * torch.tanh(self.specific_adapter[index](gate_input)))

        enhance_gate = torch.cat(enhance_gates, dim=-1)
        text_audio_gate = 1.0 + self.enhance_gate_scale * torch.tanh(relation_la)
        text_vision_gate = 1.0 + self.enhance_gate_scale * torch.tanh(relation_lv)
        text_nonverbal_gate = 1.0 + self.enhance_gate_scale * torch.tanh((relation_la + relation_lv) / 2.0)
        core_lfa_gates = {
            'modality': enhance_gate,
            'text_audio': text_audio_gate,
            'text_vision': text_vision_gate,
            'text_nonverbal': text_nonverbal_gate,
        }

        adjusted_s_l = s_l * specific_gates[0].unsqueeze(-1) + specific_residuals[0].unsqueeze(-1)
        adjusted_s_v = s_v * specific_gates[1].unsqueeze(-1) + specific_residuals[1].unsqueeze(-1)
        adjusted_s_a = s_a * specific_gates[2].unsqueeze(-1) + specific_residuals[2].unsqueeze(-1)
        adjusted_c_l = c_l * shared_gates[0].unsqueeze(-1) + shared_residuals[0].unsqueeze(-1)
        adjusted_c_v = c_v * shared_gates[1].unsqueeze(-1) + shared_residuals[1].unsqueeze(-1)
        adjusted_c_a = c_a * shared_gates[2].unsqueeze(-1) + shared_residuals[2].unsqueeze(-1)

        adjusted_s_l_summary = adjusted_s_l.mean(dim=-1)
        adjusted_s_v_summary = adjusted_s_v.mean(dim=-1)
        adjusted_s_a_summary = adjusted_s_a.mean(dim=-1)
        adjusted_c_l_summary = adjusted_c_l.mean(dim=-1)
        adjusted_c_v_summary = adjusted_c_v.mean(dim=-1)
        adjusted_c_a_summary = adjusted_c_a.mean(dim=-1)

        shared_la = F.mse_loss(adjusted_c_l_summary, adjusted_c_a_summary, reduction='none').mean(dim=-1, keepdim=True)
        shared_lv = F.mse_loss(adjusted_c_l_summary, adjusted_c_v_summary, reduction='none').mean(dim=-1, keepdim=True)
        shared_av = F.mse_loss(adjusted_c_a_summary, adjusted_c_v_summary, reduction='none').mean(dim=-1, keepdim=True)
        specific_la = torch.norm(adjusted_s_l_summary - adjusted_s_a_summary, dim=-1, keepdim=True)
        specific_lv = torch.norm(adjusted_s_l_summary - adjusted_s_v_summary, dim=-1, keepdim=True)
        specific_av = torch.norm(adjusted_s_a_summary - adjusted_s_v_summary, dim=-1, keepdim=True)
        shared_consistency = (
            support_la.detach() * shared_la
            + support_lv.detach() * shared_lv
            + support_av.detach() * shared_av
        ) / 3.0
        specific_separation = (
            conflict_la.detach() * F.relu(self.separation_margin - specific_la)
            + conflict_lv.detach() * F.relu(self.separation_margin - specific_lv)
            + conflict_av.detach() * F.relu(self.separation_margin - specific_av)
        ) / 3.0

        stats = {
            'early_conflict_la': conflict_la,
            'early_conflict_lv': conflict_lv,
            'early_conflict_av': conflict_av,
            'early_conflict_target_la': target_la,
            'early_conflict_target_lv': target_lv,
            'early_conflict_target_av': target_av,
            'early_shared_gate_l': shared_gates[0],
            'early_shared_gate_v': shared_gates[1],
            'early_shared_gate_a': shared_gates[2],
            'early_specific_gate_l': specific_gates[0],
            'early_specific_gate_v': specific_gates[1],
            'early_specific_gate_a': specific_gates[2],
            'early_enhance_gate_l': enhance_gates[0],
            'early_enhance_gate_v': enhance_gates[1],
            'early_enhance_gate_a': enhance_gates[2],
            'early_shared_residual_l': torch.norm(shared_residuals[0], dim=-1, keepdim=True),
            'early_shared_residual_v': torch.norm(shared_residuals[1], dim=-1, keepdim=True),
            'early_shared_residual_a': torch.norm(shared_residuals[2], dim=-1, keepdim=True),
            'early_specific_residual_l': torch.norm(specific_residuals[0], dim=-1, keepdim=True),
            'early_specific_residual_v': torch.norm(specific_residuals[1], dim=-1, keepdim=True),
            'early_specific_residual_a': torch.norm(specific_residuals[2], dim=-1, keepdim=True),
            'early_evidence_weight_l': evidence_weights[:, 0:1],
            'early_evidence_weight_v': evidence_weights[:, 1:2],
            'early_evidence_weight_a': evidence_weights[:, 2:3],
            'early_evidence_entropy': evidence_entropy,
            'early_s_drift_l': self._feature_drift(adjusted_s_l, s_l),
            'early_s_drift_v': self._feature_drift(adjusted_s_v, s_v),
            'early_s_drift_a': self._feature_drift(adjusted_s_a, s_a),
            'early_c_drift_l': self._feature_drift(adjusted_c_l, c_l),
            'early_c_drift_v': self._feature_drift(adjusted_c_v, c_v),
            'early_c_drift_a': self._feature_drift(adjusted_c_a, c_a),
            'early_shared_consistency': shared_consistency,
            'early_specific_separation': specific_separation,
            'graph_support_la': support_la,
            'graph_support_lv': support_lv,
            'graph_support_av': support_av,
            'graph_conflict_la': conflict_la,
            'graph_conflict_lv': conflict_lv,
            'graph_conflict_av': conflict_av,
            'graph_relation_l': relation_l,
            'graph_relation_v': relation_v,
            'graph_relation_a': relation_a,
            'graph_text_audio_gate': text_audio_gate,
            'graph_text_vision_gate': text_vision_gate,
            'graph_text_nonverbal_gate': text_nonverbal_gate,
            'graph_evidence_weights': evidence_weights,
            'graph_edge_supports': edge_supports,
            'graph_edge_conflicts': edge_conflicts,
            'graph_edge_diversity': edge_diversity,
        }
        return adjusted_s_l, adjusted_s_v, adjusted_s_a, adjusted_c_l, adjusted_c_v, adjusted_c_a, core_lfa_gates, stats


class EvidenceConflictModule(nn.Module):
    """Model sample-level evidence conflict before final multimodal fusion."""

    def __init__(
        self,
        embed_dim,
        summary_dim=50,
        hidden_dim=None,
        dropout=0.1,
        delta_scale=0.2,
        gate_scale=0.5,
        language_prior=0.2,
        reliability_temperature=1.0,
        route_temperature=1.0,
        graph_route_scale=0.5,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim
        self.delta_scale = delta_scale
        self.gate_scale = gate_scale
        self.language_prior = language_prior
        self.reliability_temperature = reliability_temperature
        self.route_temperature = route_temperature
        self.graph_route_scale = graph_route_scale

        pair_dim = embed_dim * 4 + 1
        mod_dim = embed_dim + 4

        self.conflict_mlp = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.reliability_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(mod_dim),
                    nn.Linear(mod_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(3)
            ]
        )
        self.delta_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(mod_dim),
                    nn.Linear(mod_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, embed_dim),
                )
                for _ in range(3)
            ]
        )
        self.route_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(mod_dim),
                    nn.Linear(mod_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(3)
            ]
        )
        self.summary_mlp = nn.Sequential(
            nn.LayerNorm(15),
            nn.Linear(15, summary_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(summary_dim, summary_dim),
            nn.LayerNorm(summary_dim),
        )

        for mlp in list(self.reliability_mlp) + list(self.delta_mlp) + list(self.route_mlp):
            last_linear = mlp[-1]
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

    def _pair_feature(self, left, right, logit_diff):
        return torch.cat([left, right, torch.abs(left - right), left * right, logit_diff], dim=-1)

    def _modality_feature(self, feature, logit, shared_logit, conflict_left, conflict_right):
        return torch.cat(
            [feature, logit, torch.abs(logit - shared_logit), conflict_left, conflict_right],
            dim=-1,
        )

    def _adjust_feature(self, feature, mod_feature, index):
        gate_raw = self.reliability_mlp[index](mod_feature)
        reliability = 1.0 + self.gate_scale * torch.tanh(gate_raw)
        delta = self.delta_scale * torch.tanh(self.delta_mlp[index](mod_feature))
        adjusted = feature * reliability + delta
        drift = torch.norm(adjusted - feature, dim=1) / (torch.norm(feature, dim=1) + 1e-8)
        return adjusted, reliability, drift

    def _route_evidence(self, l_feature, v_feature, a_feature, graph_weights=None):
        scores = torch.cat(
            [
                self.route_mlp[0](l_feature),
                self.route_mlp[1](v_feature),
                self.route_mlp[2](a_feature),
            ],
            dim=-1,
        )
        language_bias = scores.new_tensor([self.language_prior, 0.0, 0.0]).view(1, 3)
        if graph_weights is not None:
            scores = scores + self.graph_route_scale * torch.log(graph_weights + 1e-8)
        temperature = max(self.route_temperature, 1e-6)
        return F.softmax((scores + language_bias) / temperature, dim=-1)

    def forward(self, h_l, h_v, h_a, logit_l, logit_v, logit_a, logit_c, graph_stats=None):
        diff_la = torch.abs(logit_l - logit_a)
        diff_lv = torch.abs(logit_l - logit_v)
        diff_av = torch.abs(logit_a - logit_v)

        conflict_la = self.conflict_mlp(self._pair_feature(h_l, h_a, diff_la))
        conflict_lv = self.conflict_mlp(self._pair_feature(h_l, h_v, diff_lv))
        conflict_av = self.conflict_mlp(self._pair_feature(h_a, h_v, diff_av))

        l_feature = self._modality_feature(h_l, logit_l, logit_c, conflict_la, conflict_lv)
        v_feature = self._modality_feature(h_v, logit_v, logit_c, conflict_lv, conflict_av)
        a_feature = self._modality_feature(h_a, logit_a, logit_c, conflict_la, conflict_av)

        adjusted_l, reliability_l, drift_l = self._adjust_feature(h_l, l_feature, 0)
        adjusted_v, reliability_v, drift_v = self._adjust_feature(h_v, v_feature, 1)
        adjusted_a, reliability_a, drift_a = self._adjust_feature(h_a, a_feature, 2)

        normalized_diff_la = torch.clamp(diff_la / 3.0, 0.0, 1.0)
        normalized_diff_lv = torch.clamp(diff_lv / 3.0, 0.0, 1.0)
        normalized_diff_av = torch.clamp(diff_av / 3.0, 0.0, 1.0)

        graph_weights = None
        if graph_stats is not None:
            graph_weights = graph_stats.get('graph_evidence_weights', None)
        evidence_weights = self._route_evidence(l_feature, v_feature, a_feature, graph_weights=graph_weights)
        evidence_h = (
            evidence_weights[:, 0:1] * adjusted_l
            + evidence_weights[:, 1:2] * adjusted_v
            + evidence_weights[:, 2:3] * adjusted_a
        )
        mean_h = (adjusted_l + adjusted_v + adjusted_a) / 3.0
        evidence_drift = torch.norm(evidence_h - mean_h, dim=1) / (torch.norm(mean_h, dim=1) + 1e-8)

        target_logits = -torch.cat(
            [
                torch.abs(logit_l - logit_c),
                torch.abs(logit_v - logit_c),
                torch.abs(logit_a - logit_c),
            ],
            dim=-1,
        ) / max(self.reliability_temperature, 1e-6)
        reliability_target = F.softmax(target_logits, dim=-1).detach()
        evidence_entropy = -(evidence_weights * torch.log(evidence_weights + 1e-8)).sum(dim=-1)

        summary_input = torch.cat(
            [
                conflict_la,
                conflict_lv,
                conflict_av,
                reliability_l,
                reliability_v,
                reliability_a,
                normalized_diff_la,
                normalized_diff_lv,
                normalized_diff_av,
                evidence_weights[:, 0:1],
                evidence_weights[:, 1:2],
                evidence_weights[:, 2:3],
                reliability_target[:, 0:1],
                reliability_target[:, 1:2],
                reliability_target[:, 2:3],
            ],
            dim=-1,
        )
        conflict_summary = self.summary_mlp(summary_input)

        stats = {
            'conflict_la': conflict_la,
            'conflict_lv': conflict_lv,
            'conflict_av': conflict_av,
            'conflict_target_la': normalized_diff_la.detach(),
            'conflict_target_lv': normalized_diff_lv.detach(),
            'conflict_target_av': normalized_diff_av.detach(),
            'reliability_l': reliability_l,
            'reliability_v': reliability_v,
            'reliability_a': reliability_a,
            'feature_drift_l': drift_l,
            'feature_drift_v': drift_v,
            'feature_drift_a': drift_a,
            'evidence_weight_l': evidence_weights[:, 0:1],
            'evidence_weight_v': evidence_weights[:, 1:2],
            'evidence_weight_a': evidence_weights[:, 2:3],
            'reliability_target_l': reliability_target[:, 0:1],
            'reliability_target_v': reliability_target[:, 1:2],
            'reliability_target_a': reliability_target[:, 2:3],
            'evidence_weights': evidence_weights,
            'reliability_target': reliability_target,
            'evidence_entropy': evidence_entropy,
            'evidence_drift': evidence_drift,
        }
        if graph_weights is not None:
            stats['graph_route_prior_l'] = graph_weights[:, 0:1]
            stats['graph_route_prior_v'] = graph_weights[:, 1:2]
            stats['graph_route_prior_a'] = graph_weights[:, 2:3]
        return adjusted_l, adjusted_v, adjusted_a, evidence_h, conflict_summary, stats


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
        self.use_evidence_conflict = getattr(args, 'use_evidence_conflict', False)
        self.use_evidence_aware_flow = getattr(args, 'use_evidence_aware_flow', False)
        self.use_text_prior_evidence_graph = getattr(args, 'use_text_prior_evidence_graph', False)
        self.evidence_residual_alpha = getattr(args, 'evidence_residual_alpha', 0.0)
        self.conflict_summary_dim = getattr(args, 'conflict_summary_dim', self.d_l)
        combined_dim = (self.d_l + self.d_a + self.d_v ) + self.d_l * 3
        if self.use_evidence_conflict:
            combined_dim += self.d_l + self.conflict_summary_dim

        output_dim = 1

        self.use_token_alignment = getattr(args, 'use_token_alignment', True)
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

        if self.use_token_alignment:
            token_align_heads = getattr(args, 'token_align_heads', 5)
            self.token_alignment = TokenAlignmentModule(self.d_l, token_align_heads)
        if self.use_core_lfa_upgrade:
            self.core_lfa_upgrade = CoreLanguageGuidedInteractionModule(
                embed_dim=self.d_l,
                num_heads=getattr(args, 'clfa_num_heads', self.num_heads),
                hidden_dim=getattr(args, 'clfa_hidden_dim', self.d_l),
                dropout=getattr(args, 'clfa_dropout', 0.1),
                text_alpha=getattr(args, 'clfa_text_alpha', 0.5),
                nonverbal_alpha=getattr(args, 'clfa_nonverbal_alpha', 0.8),
            )
        if self.use_evidence_aware_flow:
            if self.use_text_prior_evidence_graph:
                self.evidence_aware_flow = TextPriorEvidenceGraphModule(
                    embed_dim=self.d_l,
                    hidden_dim=getattr(args, 'eaf_hidden_dim', self.d_l),
                    dropout=getattr(args, 'eaf_dropout', 0.1),
                    disentangle_gate_scale=getattr(args, 'eaf_disentangle_gate_scale', 0.12),
                    enhance_gate_scale=getattr(args, 'eaf_enhance_gate_scale', 0.2),
                    language_prior=getattr(args, 'eaf_language_prior', 0.35),
                    nontext_edge_scale=getattr(args, 'eaf_nontext_edge_scale', 0.3),
                    reliability_temperature=getattr(args, 'eaf_reliability_temperature', 0.8),
                    separation_margin=getattr(args, 'eaf_separation_margin', 0.5),
                    residual_scale=getattr(args, 'eaf_residual_scale', 0.05),
                )
            else:
                self.evidence_aware_flow = EvidenceAwareFlowModule(
                    embed_dim=self.d_l,
                    hidden_dim=getattr(args, 'eaf_hidden_dim', self.d_l),
                    dropout=getattr(args, 'eaf_dropout', 0.1),
                    disentangle_gate_scale=getattr(args, 'eaf_disentangle_gate_scale', 0.15),
                    enhance_gate_scale=getattr(args, 'eaf_enhance_gate_scale', 0.25),
                    language_prior=getattr(args, 'eaf_language_prior', 0.2),
                    separation_margin=getattr(args, 'eaf_separation_margin', 0.5),
                )
        if self.use_evidence_conflict:
            self.evidence_conflict = EvidenceConflictModule(
                embed_dim=self.d_l,
                summary_dim=self.conflict_summary_dim,
                hidden_dim=getattr(args, 'conflict_hidden_dim', self.d_l),
                dropout=getattr(args, 'conflict_dropout', 0.1),
                delta_scale=getattr(args, 'conflict_delta_scale', 0.2),
                gate_scale=getattr(args, 'conflict_gate_scale', 0.5),
                language_prior=getattr(args, 'conflict_language_prior', 0.2),
                reliability_temperature=getattr(args, 'conflict_reliability_temperature', 1.0),
                route_temperature=getattr(args, 'conflict_route_temperature', 1.0),
                graph_route_scale=getattr(args, 'conflict_graph_route_scale', 0.5),
            )
            self.out_layer_evidence = nn.Linear(self.d_l, output_dim)
        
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

        early_evidence_stats = None
        early_enhance_gates = None
        if self.use_evidence_aware_flow:
            (
                s_l,
                s_v,
                s_a,
                c_l,
                c_v,
                c_a,
                early_enhance_gates,
                early_evidence_stats,
            ) = self.evidence_aware_flow(s_l, s_v, s_a, c_l, c_v, c_a)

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
            ) = self.core_lfa_upgrade(s_l, s_v, s_a, evidence_gates=early_enhance_gates)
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
        
        #fusion (改用LayerNorm替代sigmoid，避免梯度消失)
        last_h_l = self.projector_ln_l(self.projector_l(fusion_h_l))
        last_h_v = self.projector_ln_v(self.projector_v(hs_proj_v_high))
        last_h_a = self.projector_ln_a(self.projector_a(hs_proj_a_high))
        c_fusion = self.projector_ln_c(self.projector_c(c_fusion))

        if self.use_token_alignment:
            aligned_v, aligned_a = self.token_alignment(s_l, s_v, s_a)
            s_v = s_v + 0.3 * aligned_v
            s_a = s_a + 0.3 * aligned_a

        conflict_stats = None
        logits_evidence = None
        if self.use_evidence_conflict:
            (
                last_h_l,
                last_h_v,
                last_h_a,
                evidence_h,
                conflict_summary,
                conflict_stats,
            ) = self.evidence_conflict(
                last_h_l,
                last_h_v,
                last_h_a,
                logits_l_high,
                logits_v_high,
                logits_a_high,
                logits_c,
                graph_stats=early_evidence_stats,
            )
            logits_evidence = self.out_layer_evidence(evidence_h)
            last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion, evidence_h, conflict_summary], dim=1)
        else:
            last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)
        #prediction
        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs
        last_hs_proj = self.layer_norm_final(last_hs_proj)  # 新增：LayerNorm稳定训练

        output = self.out_layer(last_hs_proj)
        if logits_evidence is not None and self.evidence_residual_alpha > 0.0:
            output = output + self.evidence_residual_alpha * logits_evidence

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
            'logits_evidence': logits_evidence,
            'output_logit': output,
        }
        if core_lfa_gates is not None:
            res['core_lfa_gates'] = core_lfa_gates
            res['core_lfa_attentions'] = core_lfa_attentions
        if early_evidence_stats is not None:
            res['early_evidence_stats'] = early_evidence_stats
        if conflict_stats is not None:
            res['conflict_stats'] = conflict_stats
        return res
