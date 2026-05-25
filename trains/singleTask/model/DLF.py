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
        
        #fusion (改用LayerNorm替代sigmoid，避免梯度消失)
        last_h_l = self.projector_ln_l(self.projector_l(fusion_h_l))
        last_h_v = self.projector_ln_v(self.projector_v(hs_proj_v_high))
        last_h_a = self.projector_ln_a(self.projector_a(hs_proj_a_high))
        c_fusion = self.projector_ln_c(self.projector_c(c_fusion))

        if self.use_token_alignment:
            aligned_v, aligned_a = self.token_alignment(s_l, s_v, s_a)
            s_v = s_v + 0.3 * aligned_v
            s_a = s_a + 0.3 * aligned_a

        last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)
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
        if core_lfa_gates is not None:
            res['core_lfa_gates'] = core_lfa_gates
            res['core_lfa_attentions'] = core_lfa_attentions
        return res
