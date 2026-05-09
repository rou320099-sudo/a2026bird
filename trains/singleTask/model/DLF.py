"""
here is the mian backbone for DLF
CG-MI-Fusion: Causal-Gated-MI Fusion Framework
- MI解耦增强 (借鉴MIMRL)
- Token级对齐 (借鉴FMFN)
- 因果门控融合 (借鉴AtCAF + MSG)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ========== CG-MI-Fusion 新增模块 ==========

class MIEstimator(nn.Module):
    """互信息估计网络 (基于MINE方法)"""
    def __init__(self, embed_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x1, x2):
        # 边缘分布估计
        joint = torch.cat([x1.mean(dim=0), x2.mean(dim=0)], dim=-1)
        # shuffle用于构造边缘分布
        x2_shuffle = x2[torch.randperm(x2.size(0))]
        marginal = torch.cat([x1.mean(dim=0), x2_shuffle.mean(dim=0)], dim=-1)
        # MI估计 (MINE公式简化版)
        mi = self.net(joint).mean() - torch.log(torch.exp(self.net(marginal)).mean() + 1e-8)
        return mi

class MIConstraintModule(nn.Module):
    """MI解耦增强模块 - 借鉴MIMRL"""
    def __init__(self, embed_dim, estimator_dim=128):
        super().__init__()
        self.mi_estimator_sc = MIEstimator(embed_dim, estimator_dim)
        self.mi_estimator_cc = MIEstimator(embed_dim, estimator_dim)

    def forward(self, s_l, s_v, s_a, c_l, c_v, c_a):
        # 最小化s-c互信息 (确保解耦)
        mi_sc_l = self.mi_estimator_sc(s_l, c_l)
        mi_sc_v = self.mi_estimator_sc(s_v, c_v)
        mi_sc_a = self.mi_estimator_sc(s_a, c_a)
        mi_sc = mi_sc_l + mi_sc_v + mi_sc_a

        # 最大化c-c互信息 (共享特征一致性)
        mi_cc_lv = self.mi_estimator_cc(c_l, c_v)
        mi_cc_la = self.mi_estimator_cc(c_l, c_a)
        mi_cc = mi_cc_lv + mi_cc_la

        # MI损失: 最小化s-c, 最大化c-c
        return mi_sc - 0.1 * mi_cc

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
    """因果门控融合模块 - 借鉴AtCAF + MSG"""
    def __init__(self, embed_dim, gate_dim=32):
        super().__init__()
        self.embed_dim = embed_dim

        # MSG: 门控网络
        self.gate_net = nn.Sequential(
            nn.Linear(4, gate_dim),
            nn.ReLU(),
            nn.Linear(gate_dim, 4),
            nn.Softmax(dim=-1)
        )

        # AtCAF: 因果注意力
        self.causal_attn = nn.MultiheadAttention(embed_dim, 5, batch_first=True)

        # 因果效应投影 (embed_dim -> embed_dim*2)
        self.causal_proj = nn.Linear(embed_dim, embed_dim * 2)

        # 融合输出
        self.fusion_proj = nn.Linear(embed_dim * 4, embed_dim * 2)

    def forward(self, f_l, f_v, f_a, f_c):
        """
        输入: 各模态特征 [batch, embed_dim]
        输出: fused [batch, embed_dim*2], gates [batch, 4]
        """
        batch = f_l.size(0)
        features = [f_l, f_v, f_a, f_c]

        # ========== MSG: 动态门控 ==========
        # 基于特征方差评估模态质量
        quality_scores = []
        for f in features:
            q = torch.var(f, dim=-1, unbiased=False).unsqueeze(-1)
            quality_scores.append(q)
        quality_scores = torch.cat(quality_scores, dim=-1)  # [batch, 4]

        # 生成门控权重
        gates = self.gate_net(quality_scores)  # [batch, 4]

        # 门控加权 (避免额外维度)
        gated_features = []
        for i, f in enumerate(features):
            gated_features.append(gates[:, i].unsqueeze(1) * f)  # [batch, embed_dim]

        # ========== AtCAF: 因果注意力 ==========
        # 构建序列 [batch, 4, embed_dim]
        gated_seq = torch.stack(gated_features, dim=1)

        # 真实场景因果注意力
        output_real, _ = self.causal_attn(gated_seq, gated_seq, gated_seq)
        output_real = output_real.mean(dim=1)  # [batch, embed_dim]

        # 反事实推理 (假设视觉模态不存在)
        cf_features = [f_l, torch.zeros_like(f_v), f_a, f_c]
        cf_seq = torch.stack(cf_features, dim=1)
        output_cf, _ = self.causal_attn(cf_seq, cf_seq, cf_seq)
        output_cf = output_cf.mean(dim=1)

        # 因果效应
        causal_effect = output_real - output_cf
        causal_effect = self.causal_proj(causal_effect)  # [batch, embed_dim*2]

        # ========== 最终融合 ==========
        fused = self.fusion_proj(torch.cat(gated_features, dim=-1))
        fused = fused + causal_effect

        return fused, gates

# ========== DLF主模型 ==========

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

        # for calculate cosine sim between s_x
        self.proj_cosine_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)     
        self.proj_cosine_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.proj_cosine_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        # for align c_l, c_v, c_a
        self.align_c_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.align_c_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.align_c_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        self.self_attentions_c_l = self.get_network(self_type='l')
        self.self_attentions_c_v = self.get_network(self_type='v')
        self.self_attentions_c_a = self.get_network(self_type='a')

        self.proj1_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.proj2_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.out_layer_c = nn.Linear(self.d_l * 3, output_dim)


        # 4 Multimodal Crossmodal Attentions
        self.trans_l_with_a = self.get_network(self_type='la', layers = self.layers)  
        self.trans_l_with_v = self.get_network(self_type='lv', layers = self.layers) 
        self.trans_a_with_l = self.get_network(self_type='al')
        self.trans_a_with_v = self.get_network(self_type='av')
        self.trans_v_with_l = self.get_network(self_type='vl')
        self.trans_v_with_a = self.get_network(self_type='va')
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
        
        # 8. final project
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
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
                gate_net_dim = getattr(args, 'gate_net_dim', 32)
                self.causal_gate_fusion = CausalGatedFusionModule(self.d_l, gate_net_dim)
                # c_proj维度对齐 (150 -> 50)
                self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)
                # 替换融合输出层维度
                self.cg_fusion_proj = nn.Linear(self.d_l * 2, combined_dim)
        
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
        
        #fusion
        last_h_l = torch.sigmoid(self.projector_l(hs_proj_l_high))
        last_h_v = torch.sigmoid(self.projector_v(hs_proj_v_high))
        last_h_a = torch.sigmoid(self.projector_a(hs_proj_a_high))
        c_fusion = torch.sigmoid(self.projector_c(c_fusion))

        # ========== CG-MI-Fusion融合逻辑 (带消融开关) ==========
        mi_loss = 0
        gates = None
        causal_effect = None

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
                # 将对齐特征融入LFA输入
                s_v_enhanced = s_v + 0.1 * aligned_v
                s_a_enhanced = s_a + 0.1 * aligned_a

            # 因果门控融合 (替换原concat融合)
            if self.use_causal_gate_fusion:
                # 需要将c_proj投影到统一维度 (150 -> 50)
                c_proj_aligned = self.projector_c_aligned(c_proj)
                fused, gates = self.causal_gate_fusion(
                    hs_proj_l_high, hs_proj_v_high, hs_proj_a_high, c_proj_aligned
                )
                last_hs = self.cg_fusion_proj(fused)
            else:
                # 回退到原DLF融合
                last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)
        else:
            # 完全回退到原DLF
            last_hs = torch.cat([last_h_l, last_h_v, last_h_a, c_fusion], dim=1)   

        #prediction
        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs                          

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
            # CG-MI-Fusion新增输出
            'mi_loss': mi_loss,
            'gates': gates
        }
        return res
