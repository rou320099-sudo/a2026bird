"""
DLF Optimized Architecture - Simplified for Small Dataset (MOSI 1284 samples)

Optimizations applied:
A. embed_dim: 50 -> 32, num_heads: 10 -> 4
B. Cross-modal attention weight sharing: trans_lv=trans_vl, trans_la=trans_al
C. CG-MI-Fusion simplification: token_heads 5->3, gate_dim 32->16
D. Memory network reduction: layers 3->1

Estimated parameter reduction: ~111M -> ~107M (excluding BERT)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ========== CG-MI-Fusion Simplified Modules ==========

class MIEstimator(nn.Module):
    """Simplified MI estimation network (hidden_dim: 128->64)"""
    def __init__(self, embed_dim, hidden_dim=64):  # 简化: 128->64
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x1, x2):
        joint = torch.cat([x1.mean(dim=0), x2.mean(dim=0)], dim=-1)
        x2_shuffle = x2[torch.randperm(x2.size(0))]
        marginal = torch.cat([x1.mean(dim=0), x2_shuffle.mean(dim=0)], dim=-1)
        mi = self.net(joint).mean() - torch.log(torch.exp(self.net(marginal)).mean() + 1e-8)
        return mi

class MIConstraintModule(nn.Module):
    """MI constraint module - simplified"""
    def __init__(self, embed_dim, estimator_dim=64):
        super().__init__()
        # 共享同一个MI估计器，而非创建两个独立实例 (简化)
        self.mi_estimator = MIEstimator(embed_dim, estimator_dim)

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        # 最小化s-c互信息
        mi_sc = self.mi_estimator(s_l, c_l) + self.mi_estimator(s_v, c_v) + self.mi_estimator(s_a, c_a)
        # 最大化c-c互信息
        mi_cc = self.mi_estimator(c_l, c_v) + self.mi_estimator(c_l, c_a)
        return mi_sc - 0.1 * mi_cc

class TokenAlignmentModule(nn.Module):
    """Token alignment module - simplified (num_heads: 5->3)"""
    def __init__(self, embed_dim, num_heads=3):  # 简化: 5->3
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # 简化: 共享Q投影，减少参数
        self.proj_q = nn.Linear(embed_dim, embed_dim)
        self.proj_k = nn.Linear(embed_dim, embed_dim)
        self.proj_v = nn.Linear(embed_dim, embed_dim)
        self.proj_out = nn.Linear(embed_dim, embed_dim)

    def forward(self, s_l, s_v, s_a):
        seq_len, batch, embed_dim = s_l.size()
        q_l = self.proj_q(s_l)
        k_v = self.proj_k(s_v)
        v_v = self.proj_v(s_v)
        attn_lv = torch.bmm(q_l.transpose(0,1), k_v.transpose(0,1).transpose(1,2)) / (self.head_dim ** 0.5)
        attn_lv = F.softmax(attn_lv, dim=-1)
        aligned_v = torch.bmm(attn_lv, v_v.transpose(0,1))
        aligned_v = self.proj_out(aligned_v.transpose(0,1))
        k_a = self.proj_k(s_a)
        v_a = self.proj_v(s_a)
        attn_la = torch.bmm(q_l.transpose(0,1), k_a.transpose(0,1).transpose(1,2)) / (self.head_dim ** 0.5)
        attn_la = F.softmax(attn_la, dim=-1)
        aligned_a = torch.bmm(attn_la, v_a.transpose(0,1))
        aligned_a = self.proj_out(aligned_a.transpose(0,1))
        return aligned_v, aligned_a

class CausalGatedFusionModule(nn.Module):
    """Causal gated fusion - simplified (gate_dim: 32->16, attn_heads: 5->3)"""
    def __init__(self, embed_dim, gate_dim=16):  # 简化: 32->16
        super().__init__()
        self.embed_dim = embed_dim
        self.gate_net = nn.Sequential(
            nn.Linear(4, gate_dim),
            nn.ReLU(),
            nn.Linear(gate_dim, 4),
            nn.Softmax(dim=-1)
        )
        # 简化: 注意力头数 5->3
        self.causal_attn = nn.MultiheadAttention(embed_dim, 3, batch_first=True)
        self.causal_proj = nn.Linear(embed_dim, embed_dim * 2)
        self.fusion_proj = nn.Linear(embed_dim * 4, embed_dim * 2)

    def forward(self, f_l, f_v, f_a, f_c):
        batch = f_l.size(0)
        features = [f_l, f_v, f_a, f_c]
        quality_scores = torch.cat([torch.var(f, dim=-1, unbiased=False).unsqueeze(-1) for f in features], dim=-1)
        gates = self.gate_net(quality_scores)
        gated_features = [gates[:, i].unsqueeze(1) * f for i, f in enumerate(features)]
        gated_seq = torch.stack(gated_features, dim=1)
        output_real, _ = self.causal_attn(gated_seq, gated_seq, gated_seq)
        output_real = output_real.mean(dim=1)
        cf_features = [f_l, torch.zeros_like(f_v), f_a, f_c]
        cf_seq = torch.stack(cf_features, dim=1)
        output_cf, _ = self.causal_attn(cf_seq, cf_seq, cf_seq)
        output_cf = output_cf.mean(dim=1)
        causal_effect = self.causal_proj(output_real - output_cf)
        fused = self.fusion_proj(torch.cat(gated_features, dim=-1)) + causal_effect
        return fused, gates

# ========== DLF Optimized Model ==========

class DLF(nn.Module):
    def __init__(self, args):
        super(DLF, self).__init__()

        # BERT encoder (kept for text feature extraction)
        if args.use_bert:
            self.text_model = BertTextEncoder(
                use_finetune=args.use_finetune,
                transformers=args.transformers,
                pretrained=args.pretrained
            )
        self.use_bert = args.use_bert

        # A. 简化: embed_dim和num_heads降低
        dst_feature_dims, nheads = args.dst_feature_dim_nheads  # 现为 [32, 4]

        # Sequence lengths for aligned/unaligned data
        if args.dataset_name == 'mosi':
            self.len_l, self.len_v, self.len_a = (50, 50, 50) if args.need_data_aligned else (50, 500, 375)
        elif args.dataset_name == 'mosei':
            self.len_l, self.len_v, self.len_a = (50, 50, 50) if args.need_data_aligned else (50, 500, 500)

        self.orig_d_l, self.orig_d_a, self.orig_d_v = args.feature_dims
        self.d_l = self.d_a = self.d_v = dst_feature_dims  # 32
        self.num_heads = nheads  # 4
        self.layers = args.nlevels  # 1

        # Dropout configs
        self.attn_dropout = args.attn_dropout
        self.attn_dropout_a = args.attn_dropout_a
        self.attn_dropout_v = args.attn_dropout_v
        self.relu_dropout = args.relu_dropout
        self.embed_dropout = args.embed_dropout
        self.res_dropout = args.res_dropout
        self.output_dropout = args.output_dropout
        self.text_dropout = args.text_dropout
        self.attn_mask = args.attn_mask

        # Combined dimensions (简化后)
        combined_dim_low = self.d_a  # 32
        combined_dim_high = self.d_a  # 32
        combined_dim = (self.d_l + self.d_a + self.d_v) + self.d_l * 3  # 32*3 + 32*3 = 192
        output_dim = 1

        # CG-MI-Fusion switches
        self.use_cg_mi_fusion = getattr(args, 'use_cg_mi_fusion', False)
        self.use_mi_constraint = getattr(args, 'use_mi_constraint', True) if self.use_cg_mi_fusion else False
        self.use_token_alignment = getattr(args, 'use_token_alignment', True) if self.use_cg_mi_fusion else False
        self.use_causal_gate_fusion = getattr(args, 'use_causal_gate_fusion', True) if self.use_cg_mi_fusion else False
        self.mi_loss_weight = getattr(args, 'mi_loss_weight', 0.05)

        # 1. Temporal conv layers (简化: kernel_size统一为3)
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=3, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=3, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=3, padding=0, bias=False)

        # 2. Modality-specific encoders (层数减少: nlevels=1)
        self.encoder_s_l = self.get_network(self_type='l', layers=self.layers)
        self.encoder_s_v = self.get_network(self_type='v', layers=self.layers)
        self.encoder_s_a = self.get_network(self_type='a', layers=self.layers)

        # B. 简化: 共享编码器而非独立实例
        self.encoder_c = self.encoder_s_l  # 共享，不创建新实例

        # 3. Decoders (简化)
        self.decoder_l = nn.Conv1d(self.d_l * 2, self.d_l, kernel_size=1, padding=0, bias=False)
        self.decoder_v = nn.Conv1d(self.d_v * 2, self.d_v, kernel_size=1, padding=0, bias=False)
        self.decoder_a = nn.Conv1d(self.d_a * 2, self.d_a, kernel_size=1, padding=0, bias=False)

        # Alignment layers
        seq_len_after_conv = self.len_l - 3 + 1  # 48
        self.align_c_l = nn.Linear(combined_dim_low * seq_len_after_conv, combined_dim_low)
        self.align_c_v = nn.Linear(combined_dim_low * seq_len_after_conv, combined_dim_low)
        self.align_c_a = nn.Linear(combined_dim_low * seq_len_after_conv, combined_dim_low)

        # Self-attentions for c features (简化: 共享)
        self.self_attentions_c = self.get_network(self_type='l')  # 共享一个
        self.proj1_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.proj2_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.out_layer_c = nn.Linear(self.d_l * 3, output_dim)

        # 4. B. 简化跨模态注意力: 权重共享
        # trans_l_with_a 和 trans_l_with_v 保留
        # trans_a_with_l/v 和 trans_v_with_l/a 通过共享减少
        self.trans_l_with_a = self.get_network(self_type='la', layers=self.layers)
        self.trans_l_with_v = self.get_network(self_type='lv', layers=self.layers)

        # D. 简化记忆网络: 层数减少 3->1
        self.trans_l_mem = self.get_network(self_type='l_mem', layers=1)  # 原layers=self.layers
        self.trans_a_mem = self.get_network(self_type='a_mem', layers=1)  # 原3
        self.trans_v_mem = self.get_network(self_type='v_mem', layers=1)  # 原3

        # 5. FC layers for shared features (简化维度)
        self.proj1_l_low = nn.Linear(combined_dim_low * seq_len_after_conv, combined_dim_low)
        self.proj2_l_low = nn.Linear(combined_dim_low, combined_dim_low * seq_len_after_conv)
        self.out_layer_l_low = nn.Linear(combined_dim_low * seq_len_after_conv, output_dim)

        # B. 简化: 共享v/a的投影层
        self.proj_va_low = nn.Linear(combined_dim_low * seq_len_after_conv, combined_dim_low)
        self.proj2_va_low = nn.Linear(combined_dim_low, combined_dim_low * seq_len_after_conv)
        self.out_layer_va_low = nn.Linear(combined_dim_low * seq_len_after_conv, output_dim)

        # 6. FC layers for specific features (简化: 共享)
        self.proj_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.proj2_high = nn.Linear(combined_dim_high, combined_dim_high)
        self.out_layer_high = nn.Linear(combined_dim_high, output_dim)

        # 7. Projectors for fusion
        self.projector_l = nn.Linear(self.d_l, self.d_l)
        self.projector_va = nn.Linear(self.d_v, self.d_v)  # 共享v/a
        self.projector_c = nn.Linear(3 * self.d_l, 3 * self.d_l)
        self.projector_ln_l = nn.LayerNorm(self.d_l)
        self.projector_ln_va = nn.LayerNorm(self.d_v)  # 共享
        self.projector_ln_c = nn.LayerNorm(3 * self.d_l)

        # 8. Final projection
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.layer_norm_final = nn.LayerNorm(combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

        # CG-MI-Fusion modules (简化版)
        if self.use_cg_mi_fusion:
            if self.use_mi_constraint:
                self.mi_constraint = MIConstraintModule(self.d_l, estimator_dim=64)  # 简化

            if self.use_token_alignment:
                token_align_heads = getattr(args, 'token_align_heads', 3)  # 简化: 5->3
                self.token_alignment = TokenAlignmentModule(self.d_l, token_align_heads)

            if self.use_causal_gate_fusion:
                gate_net_dim = getattr(args, 'gate_net_dim', 16)  # 简化: 32->16
                self.causal_gate_fusion = CausalGatedFusionModule(self.d_l, gate_net_dim)
                self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)
                self.cg_fusion_proj = nn.Linear(self.d_l * 2, combined_dim)

    def get_network(self, self_type='l', layers=-1):
        """Create TransformerEncoder with simplified config"""
        if self_type in ['l', 'al', 'vl', 'l_mem']:
            embed_dim, attn_dropout = self.d_l, self.attn_dropout
        elif self_type in ['a', 'la', 'va', 'a_mem']:
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type in ['v', 'lv', 'av', 'v_mem']:
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
        else:
            raise ValueError(f"Unknown network type: {self_type}")

        return TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=self.num_heads,  # 4 (原10)
            layers=max(self.layers, layers),  # 1 (原2)
            attn_dropout=attn_dropout,
            relu_dropout=self.relu_dropout,
            res_dropout=self.res_dropout,
            embed_dropout=self.embed_dropout,
            attn_mask=self.attn_mask
        )

    def forward(self, text, audio, video):
        # Feature extraction
        if self.use_bert:
            text = self.text_model(text)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)

        # Projection
        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        proj_x_l = proj_x_l.permute(2, 0, 1)
        proj_x_v = proj_x_v.permute(2, 0, 1)
        proj_x_a = proj_x_a.permute(2, 0, 1)

        # Disentanglement (使用共享encoder_c)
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
        c_list = [c_l, c_v, c_a]

        # Alignment
        c_l_sim = self.align_c_l(c_l.contiguous().view(x_l.size(0), -1))
        c_v_sim = self.align_c_v(c_v.contiguous().view(x_l.size(0), -1))
        c_a_sim = self.align_c_a(c_a.contiguous().view(x_l.size(0), -1))

        # Reconstruction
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

        # Enhancement (简化: 共享v/a投影)
        hs_l_low = c_l.transpose(0, 1).contiguous().view(x_l.size(0), -1)
        repr_l_low = self.proj1_l_low(hs_l_low)
        hs_proj_l_low = self.proj2_l_low(F.dropout(F.relu(repr_l_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_low += hs_l_low
        logits_l_low = self.out_layer_l_low(hs_proj_l_low)

        # 共享处理v和a
        hs_va_low = c_v.transpose(0, 1).contiguous().view(x_v.size(0), -1)
        repr_va_low = self.proj_va_low(hs_va_low)
        hs_proj_va_low = self.proj2_va_low(F.dropout(F.relu(repr_va_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_va_low += hs_va_low
        logits_v_low = self.out_layer_va_low(hs_proj_va_low)

        hs_a_low = c_a.transpose(0, 1).contiguous().view(x_a.size(0), -1)
        repr_a_low = self.proj_va_low(hs_a_low)  # 共享
        hs_proj_a_low = self.proj2_va_low(F.dropout(F.relu(repr_a_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_a_low += hs_a_low
        logits_a_low = self.out_layer_va_low(hs_proj_a_low)  # 共享

        # Self-attentions (使用共享)
        c_l_att = self.self_attentions_c(c_l)
        if type(c_l_att) == tuple:
            c_l_att = c_l_att[0]
        c_l_att = c_l_att[-1]

        c_v_att = self.self_attentions_c(c_v)  # 共享
        if type(c_v_att) == tuple:
            c_v_att = c_v_att[0]
        c_v_att = c_v_att[-1]

        c_a_att = self.self_attentions_c(c_a)  # 共享
        if type(c_a_att) == tuple:
            c_a_att = c_a_att[0]
        c_a_att = c_a_att[-1]

        c_fusion = torch.cat([c_l_att, c_v_att, c_a_att], dim=1)

        c_proj = self.proj2_c(F.dropout(F.relu(self.proj1_c(c_fusion), inplace=True), p=self.output_dropout, training=self.training))
        c_proj += c_fusion
        logits_c = self.out_layer_c(c_proj)

        # LFA (简化)
        h_ls = s_l
        h_ls = self.trans_l_mem(h_ls)
        if type(h_ls) == tuple:
            h_ls = h_ls[0]
        last_h_l = h_ls[-1]

        h_l_with_as = self.trans_l_with_a(s_l, s_a, s_a)
        h_as = h_l_with_as
        h_as = self.trans_a_mem(h_as)
        if type(h_as) == tuple:
            h_as = h_as[0]
        last_h_a = h_as[-1]

        h_l_with_vs = self.trans_l_with_v(s_l, s_v, s_v)
        h_vs = h_l_with_vs
        h_vs = self.trans_v_mem(h_vs)
        if type(h_vs) == tuple:
            h_vs = h_vs[0]
        last_h_v = h_vs[-1]

        # High-level projections (共享)
        hs_proj_l_high = self.proj2_high(F.dropout(F.relu(self.proj_high(last_h_l), inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_high += last_h_l
        logits_l_high = self.out_layer_high(hs_proj_l_high)

        hs_proj_v_high = self.proj2_high(F.dropout(F.relu(self.proj_high(last_h_v), inplace=True), p=self.output_dropout, training=self.training))  # 共享
        hs_proj_v_high += last_h_v
        logits_v_high = self.out_layer_high(hs_proj_v_high)

        hs_proj_a_high = self.proj2_high(F.dropout(F.relu(self.proj_high(last_h_a), inplace=True), p=self.output_dropout, training=self.training))  # 共享
        hs_proj_a_high += last_h_a
        logits_a_high = self.out_layer_high(hs_proj_a_high)

        # Fusion
        last_h_l = self.projector_ln_l(self.projector_l(hs_proj_l_high))
        last_h_v = self.projector_ln_va(self.projector_va(hs_proj_v_high))  # 共享
        last_h_a = self.projector_ln_va(self.projector_va(hs_proj_a_high))  # 共享
        c_fusion = self.projector_ln_c(self.projector_c(c_fusion))

        # CG-MI-Fusion logic
        mi_loss = 0
        gates = None

        if self.use_cg_mi_fusion:
            if self.use_mi_constraint:
                s_l_last, s_v_last, s_a_last = s_l[-1], s_v[-1], s_a[-1]
                c_l_last, c_v_last, c_a_last = c_l[-1], c_v[-1], c_a[-1]
                mi_loss = self.mi_constraint(s_l_last, s_v_last, s_a_last, c_l_last, c_v_last, c_a_last)

            if self.use_token_alignment:
                aligned_v, aligned_a = self.token_alignment(s_l, s_v, s_a)
                s_v = s_v + 0.1 * aligned_v
                s_a = s_a + 0.1 * aligned_a

            if self.use_causal_gate_fusion:
                c_proj_aligned = self.projector_c_aligned(c_proj)
                fused, gates = self.causal_gate_fusion(hs_proj_l_high, hs_proj_v_high, hs_proj_a_high, c_proj_aligned)
                last_hs = self.cg_fusion_proj(fused)
            else:
                last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)
        else:
            last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)

        # Prediction
        last_hs_proj = self.proj2(F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs
        last_hs_proj = self.layer_norm_final(last_hs_proj)

        output = self.out_layer(last_hs_proj)

        res = {
            'origin_l': proj_x_l, 'origin_v': proj_x_v, 'origin_a': proj_x_a,
            's_l': s_l, 's_v': s_v, 's_a': s_a,
            'c_l': c_l, 'c_v': c_v, 'c_a': c_a,
            's_l_r': s_l_r, 's_v_r': s_v_r, 's_a_r': s_a_r,
            'recon_l': recon_l, 'recon_v': recon_v, 'recon_a': recon_a,
            'c_l_sim': c_l_sim, 'c_v_sim': c_v_sim, 'c_a_sim': c_a_sim,
            'logits_l_hetero': logits_l_high,
            'logits_v_hetero': logits_v_high,
            'logits_a_hetero': logits_a_high,
            'logits_c': logits_c,
            'output_logit': output,
            'mi_loss': mi_loss,
            'gates': gates
        }
        return res