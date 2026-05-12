"""
CMDA-Net v2: Cross-Modal Disentangled Alignment Network
====================================================
基于DLF架构的解耦对齐网络，8层数据流水线 (原10层，合并L5+L8为UnifiedCrossModal):

L1  特征提取        BERT + Conv1d投影
L2  粗粒度解耦      3个独立s编码器 + 3个独立c编码器(1层, 更浅)
L3  VICReg解耦约束  方差(λ_var=25防坍缩) + 协方差(λ_cov=1去相关) + 不变性(对齐c)
L4  重构验证        s+c → decoder → recon → 独立recon_encoder → s_r
L5  统一跨模态层    UnifiedCrossModalLayer(合并原L5精炼+L8 LFA)
    - GatedCrossAttn: s_v←s_l, s_a←s_l
    - Memory Self-Attn: 各路s自注意力增强
    - 精炼门控: s→c信息转移
L6  OT分布对齐      Sinkhorn最优传输距离(c_l, c_v, c_a), ε=0.1
L7  c特征增强       align + self_attention → c_fusion → logits_c
L8  质量门控融合+预测  QualityGateFusion → proj → output

v2关键变更:
1. c编码器从2层改为1层(更浅=更少模态特有信息泄漏)
2. L5+L8合并为UnifiedCrossModalLayer(消除冗余跨模态注意力)
3. 重构验证用独立recon_encoder(不再复用s_encoder, 消除双重用途)
4. 辅助预测头重新加权: 主输出2.0, c预测0.5, s预测0.3
5. 去掉L8的s_high预测头(s预测改为直接从UnifiedCrossModal输出取)
6. combined_dim重新计算(去掉冗余预测头的维度)

数据流维度标注: [B]=batch, [S]=seq_len, [D]=embed_dim(50)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ...subNets import BertTextEncoder
from ...subNets.transformers_encoder.transformer import TransformerEncoder
from .cmda_modules import VICRegLoss, UnifiedCrossModalLayer, OTAlignment, QualityGateFusion
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"


class DLF(nn.Module):
    def __init__(self, args):
        super(DLF, self).__init__()
        if args.use_bert:
            self.text_model = BertTextEncoder(use_finetune=args.use_finetune, transformers=args.transformers,
                                              pretrained=args.pretrained)
        self.use_bert = args.use_bert
        dst_feature_dims, nheads = args.dst_feature_dim_nheads

        # 数据集参数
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
        # combined_dim = s_l + s_v + s_a + c_fusion(3D) = 6D
        combined_dim = self.d_l * 3 + self.d_l * 3
        output_dim = 1

        # ========== L1: 特征提取层 ==========
        self.proj_l = nn.Conv1d(self.orig_d_l, self.d_l, kernel_size=args.conv1d_kernel_size_l, padding=0, bias=False)
        self.proj_a = nn.Conv1d(self.orig_d_a, self.d_a, kernel_size=args.conv1d_kernel_size_a, padding=0, bias=False)
        self.proj_v = nn.Conv1d(self.orig_d_v, self.d_v, kernel_size=args.conv1d_kernel_size_v, padding=0, bias=False)

        # ========== L2: 粗粒度解耦 ==========
        # s编码器: 提取模态特有特征 (1层, 语言中心不需要太深)
        self.encoder_s_l = self.get_network(self_type='l', layers=self.layers)
        self.encoder_s_v = self.get_network(self_type='v', layers=self.layers)
        self.encoder_s_a = self.get_network(self_type='a', layers=self.layers)

        # c编码器: 1层(比s更浅, 防止拟合模态特有信息)
        c_layers = getattr(args, 'c_encoder_layers', 1)
        self.encoder_c_l = self.get_network(self_type='l', layers=c_layers)
        self.encoder_c_v = self.get_network(self_type='v', layers=c_layers)
        self.encoder_c_a = self.get_network(self_type='a', layers=c_layers)

        # ========== L3: VICReg解耦约束 ==========
        vicreg_var = getattr(args, 'vicreg_lambda_var', 25.0)
        vicreg_cov = getattr(args, 'vicreg_lambda_cov', 1.0)
        vicreg_inv = getattr(args, 'vicreg_lambda_inv', 1.0)
        self.vicreg_loss = VICRegLoss(vicreg_var, vicreg_cov, vicreg_inv)

        # ========== L4: 重构解码器 ==========
        # v3: 2层decoder增强表达力(1x1 Conv太简单, 无法精确重构)
        self.decoder_l = nn.Sequential(
            nn.Conv1d(self.d_l * 2, self.d_l, kernel_size=1, padding=0, bias=False),
            nn.GELU(),
            nn.Conv1d(self.d_l, self.d_l, kernel_size=1, padding=0, bias=False),
        )
        self.decoder_v = nn.Sequential(
            nn.Conv1d(self.d_v * 2, self.d_v, kernel_size=1, padding=0, bias=False),
            nn.GELU(),
            nn.Conv1d(self.d_v, self.d_v, kernel_size=1, padding=0, bias=False),
        )
        self.decoder_a = nn.Sequential(
            nn.Conv1d(self.d_a * 2, self.d_a, kernel_size=1, padding=0, bias=False),
            nn.GELU(),
            nn.Conv1d(self.d_a, self.d_a, kernel_size=1, padding=0, bias=False),
        )
        # v2: 复用s_encoder做重构验证, 但用detach()切断梯度
        # 这样s_r和s在同一特征空间(语义一致), 同时避免s_encoder双重用途的梯度冲突

        # ========== L5: 统一跨模态层 (合并原L5+L8) ==========
        self.unified_cross_modal = UnifiedCrossModalLayer(self.d_l, nheads, self.attn_dropout)

        # ========== L6: OT分布对齐 ==========
        ot_eps = getattr(args, 'ot_epsilon', 0.1)
        ot_iter = getattr(args, 'ot_niter', 5)
        self.ot_alignment = OTAlignment(ot_eps, ot_iter)

        # ========== L7: c特征对齐与增强 ==========
        self.align_c_l = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.align_c_v = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.align_c_a = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)

        self.self_attentions_c_l = self.get_network(self_type='l')
        self.self_attentions_c_v = self.get_network(self_type='v')
        self.self_attentions_c_a = self.get_network(self_type='a')

        self.proj1_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.proj2_c = nn.Linear(self.d_l * 3, self.d_l * 3)
        self.out_layer_c = nn.Linear(self.d_l * 3, output_dim)

        # ========== L7: c各模态预测头 (降权, 只保留c_fusion主预测) ==========
        self.proj1_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), combined_dim_low)
        self.proj2_l_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1))
        self.out_layer_l_low = nn.Linear(combined_dim_low * (self.len_l - args.conv1d_kernel_size_l + 1), output_dim)
        self.proj1_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), combined_dim_low)
        self.proj2_v_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1))
        self.out_layer_v_low = nn.Linear(combined_dim_low * (self.len_v - args.conv1d_kernel_size_v + 1), output_dim)
        self.proj1_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), combined_dim_low)
        self.proj2_a_low = nn.Linear(combined_dim_low, combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1))
        self.out_layer_a_low = nn.Linear(combined_dim_low * (self.len_a - args.conv1d_kernel_size_a + 1), output_dim)

        # ========== L5输出的s预测头 (替代原L8的s_high预测) ==========
        self.proj1_l_high = nn.Linear(combined_dim_low, combined_dim_low)
        self.proj2_l_high = nn.Linear(combined_dim_low, combined_dim_low)
        self.out_layer_l_high = nn.Linear(combined_dim_low, output_dim)
        self.proj1_v_high = nn.Linear(combined_dim_low, combined_dim_low)
        self.proj2_v_high = nn.Linear(combined_dim_low, combined_dim_low)
        self.out_layer_v_high = nn.Linear(combined_dim_low, output_dim)
        self.proj1_a_high = nn.Linear(combined_dim_low, combined_dim_low)
        self.proj2_a_high = nn.Linear(combined_dim_low, combined_dim_low)
        self.out_layer_a_high = nn.Linear(combined_dim_low, output_dim)

        # ========== L8: 质量门控融合 + 最终预测 ==========
        gate_dim = getattr(args, 'gate_net_dim', 32)
        self.quality_gate_fusion = QualityGateFusion(self.d_l, gate_dim)
        self.cg_fusion_proj = nn.Linear(self.d_l * 2, combined_dim)
        self.projector_c_aligned = nn.Linear(self.d_l * 3, self.d_l)

        # 投影层
        self.projector_l = nn.Linear(self.d_l, self.d_l)
        self.projector_v = nn.Linear(self.d_v, self.d_v)
        self.projector_a = nn.Linear(self.d_a, self.d_a)
        self.projector_c = nn.Linear(3 * self.d_l, 3 * self.d_l)
        self.projector_ln_l = nn.LayerNorm(self.d_l)
        self.projector_ln_v = nn.LayerNorm(self.d_v)
        self.projector_ln_a = nn.LayerNorm(self.d_a)
        self.projector_ln_c = nn.LayerNorm(3 * self.d_l)

        # 最终预测
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.layer_norm_final = nn.LayerNorm(combined_dim)
        self.out_layer = nn.Linear(combined_dim, output_dim)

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
            embed_dim, attn_dropout = self.d_a, self.attn_dropout_a
        elif self_type == 'v_mem':
            embed_dim, attn_dropout = self.d_v, self.attn_dropout_v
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
        """
        CMDA-Net v2 前向传播 (8层)
        输入: text[B,50,768] audio[B,50,5] video[B,50,20]
        输出: 字典 (与训练循环完全兼容)
        """
        batch_size = text.size(0)

        # ========== L1: 特征提取 ==========
        if self.use_bert:
            text = self.text_model(text)
        x_l = F.dropout(text.transpose(1, 2), p=self.text_dropout, training=self.training)
        x_a = audio.transpose(1, 2)
        x_v = video.transpose(1, 2)

        proj_x_l = x_l if self.orig_d_l == self.d_l else self.proj_l(x_l)
        proj_x_a = x_a if self.orig_d_a == self.d_a else self.proj_a(x_a)
        proj_x_v = x_v if self.orig_d_v == self.d_v else self.proj_v(x_v)

        # [B, D, S] → [S, B, D]
        proj_x_l = proj_x_l.permute(2, 0, 1)
        proj_x_v = proj_x_v.permute(2, 0, 1)
        proj_x_a = proj_x_a.permute(2, 0, 1)

        # ========== L2: 粗粒度解耦 ==========
        s_l = self.encoder_s_l(proj_x_l)   # [S, B, D]
        s_v = self.encoder_s_v(proj_x_v)
        s_a = self.encoder_s_a(proj_x_a)

        c_l = self.encoder_c_l(proj_x_l)   # [S, B, D] 独立c编码器(1层)
        c_v = self.encoder_c_v(proj_x_v)
        c_a = self.encoder_c_a(proj_x_a)

        # ========== L3: VICReg解耦约束 ==========
        # v3: 使用序列级特征 [S, B, D] → transpose → [B, S, D]
        # 展平为 [B*S, D] 计算, 解决batch=16下VICReg估计不准的问题
        s_l_seq = s_l.transpose(0, 1)  # [B, S, D]
        s_v_seq = s_v.transpose(0, 1)
        s_a_seq = s_a.transpose(0, 1)
        c_l_seq = c_l.transpose(0, 1)
        c_v_seq = c_v.transpose(0, 1)
        c_a_seq = c_a.transpose(0, 1)
        vicreg_loss, vicreg_components = self.vicreg_loss(
            s_l_seq, s_v_seq, s_a_seq, c_l_seq, c_v_seq, c_a_seq
        )

        # s/c: [S, B, D] → [B, D, S] (中间格式，用于重构)
        s_l_bds = s_l.permute(1, 2, 0)
        s_v_bds = s_v.permute(1, 2, 0)
        s_a_bds = s_a.permute(1, 2, 0)
        c_l_bds = c_l.permute(1, 2, 0)
        c_v_bds = c_v.permute(1, 2, 0)
        c_a_bds = c_a.permute(1, 2, 0)

        # ========== L4: 重构验证 ==========
        # v3: 用EMA(指数移动平均)的s_encoder做重构验证目标
        # 优点: 比detach更稳定(目标是慢速更新的, 而非每个step都变)
        # EMA在训练循环中手动更新, 不参与梯度计算
        recon_l = self.decoder_l(torch.cat([s_l_bds, c_l_bds], dim=1))  # [B, 2D, S] → [B, D, S]
        recon_v = self.decoder_v(torch.cat([s_v_bds, c_v_bds], dim=1))
        recon_a = self.decoder_a(torch.cat([s_a_bds, c_a_bds], dim=1))

        recon_l_perm = recon_l.permute(2, 0, 1)  # [S, B, D]
        recon_v_perm = recon_v.permute(2, 0, 1)
        recon_a_perm = recon_a.permute(2, 0, 1)

        # v3: 用EMA编码器计算s_r (比detach更稳定, 目标不会随训练急剧变化)
        # 如果EMA编码器不存在(首次forward), 用detach作为fallback
        ema_encoder_s_l = getattr(self, 'ema_encoder_s_l', None)
        if ema_encoder_s_l is not None:
            with torch.no_grad():
                s_l_r_enc = ema_encoder_s_l(recon_l_perm)
                s_v_r_enc = getattr(self, 'ema_encoder_s_v', None)(recon_v_perm)
                s_a_r_enc = getattr(self, 'ema_encoder_s_a', None)(recon_a_perm)
        else:
            # fallback: 用detach(训练循环中会创建EMA编码器)
            with torch.no_grad():
                s_l_r_enc = self.encoder_s_l(recon_l_perm)
                s_v_r_enc = self.encoder_s_v(recon_v_perm)
                s_a_r_enc = self.encoder_s_a(recon_a_perm)
        s_l_r = s_l_r_enc.permute(1, 2, 0)  # [B, D, S]
        s_v_r = s_v_r_enc.permute(1, 2, 0)
        s_a_r = s_a_r_enc.permute(1, 2, 0)

        # ========== L5: 统一跨模态层 (合并原L5精炼+L8 LFA) ==========
        # 输入: s/c仍为 [S, B, D] 格式
        s_l_ucm, s_v_ucm, s_a_ucm, c_l_ucm, c_v_ucm, c_a_ucm = self.unified_cross_modal(
            s_l, s_v, s_a, c_l, c_v, c_a
        )

        # 统一跨模态层输出: [S, B, D]

        # ========== L6: OT分布对齐 ==========
        c_l_last_ref = c_l_ucm[-1]  # [B, D]
        c_v_last_ref = c_v_ucm[-1]
        c_a_last_ref = c_a_ucm[-1]
        ot_loss = self.ot_alignment(c_l_last_ref, c_v_last_ref, c_a_last_ref)

        # ========== L7: c特征增强 ==========
        # align_c需要 [B, D*S] 输入
        c_l_flat = c_l_ucm.transpose(0, 1).contiguous().view(batch_size, -1)
        c_v_flat = c_v_ucm.transpose(0, 1).contiguous().view(batch_size, -1)
        c_a_flat = c_a_ucm.transpose(0, 1).contiguous().view(batch_size, -1)
        c_l_sim = self.align_c_l(c_l_flat)
        c_v_sim = self.align_c_v(c_v_flat)
        c_a_sim = self.align_c_a(c_a_flat)

        # c low预测 (各模态c的独立预测)
        hs_l_low = c_l_ucm.transpose(0, 1).contiguous().view(batch_size, -1)
        repr_l_low = self.proj1_l_low(hs_l_low)
        hs_proj_l_low = self.proj2_l_low(
            F.dropout(F.relu(repr_l_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_l_low += hs_l_low
        logits_l_low = self.out_layer_l_low(hs_proj_l_low)

        hs_v_low = c_v_ucm.transpose(0, 1).contiguous().view(batch_size, -1)
        repr_v_low = self.proj1_v_low(hs_v_low)
        hs_proj_v_low = self.proj2_v_low(
            F.dropout(F.relu(repr_v_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_v_low += hs_v_low
        logits_v_low = self.out_layer_v_low(hs_proj_v_low)

        hs_a_low = c_a_ucm.transpose(0, 1).contiguous().view(batch_size, -1)
        repr_a_low = self.proj1_a_low(hs_a_low)
        hs_proj_a_low = self.proj2_a_low(
            F.dropout(F.relu(repr_a_low, inplace=True), p=self.output_dropout, training=self.training))
        hs_proj_a_low += hs_a_low
        logits_a_low = self.out_layer_a_low(hs_proj_a_low)

        # c self-attention
        c_l_att = self.self_attentions_c_l(c_l_ucm)
        if type(c_l_att) == tuple:
            c_l_att = c_l_att[0]
        c_l_att = c_l_att[-1]  # [B, D]

        c_v_att = self.self_attentions_c_v(c_v_ucm)
        if type(c_v_att) == tuple:
            c_v_att = c_v_att[0]
        c_v_att = c_v_att[-1]

        c_a_att = self.self_attentions_c_a(c_a_ucm)
        if type(c_a_att) == tuple:
            c_a_att = c_a_att[0]
        c_a_att = c_a_att[-1]

        c_fusion = torch.cat([c_l_att, c_v_att, c_a_att], dim=1)  # [B, 3D]

        c_proj = self.proj2_c(
            F.dropout(F.relu(self.proj1_c(c_fusion), inplace=True), p=self.output_dropout,
                      training=self.training))
        c_proj += c_fusion
        logits_c = self.out_layer_c(c_proj)

        # ========== L5输出的s预测头 (替代原L8) ==========
        # s_l_ucm/s_v_ucm/s_a_ucm: [S, B, D], 取[-1]做预测
        last_h_l = s_l_ucm[-1]  # [B, D]
        last_h_v = s_v_ucm[-1]
        last_h_a = s_a_ucm[-1]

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

        # ========== L8: 质量门控融合 + 最终预测 ==========
        c_proj_aligned = self.projector_c_aligned(c_proj)
        fused, gates, gate_entropy = self.quality_gate_fusion(
            hs_proj_l_high, hs_proj_v_high, hs_proj_a_high, c_proj_aligned
        )
        last_hs = self.cg_fusion_proj(fused)

        # 最终预测
        last_hs_proj = self.proj2(
            F.dropout(F.relu(self.proj1(last_hs), inplace=True), p=self.output_dropout, training=self.training))
        last_hs_proj += last_hs
        last_hs_proj = self.layer_norm_final(last_hs_proj)
        output = self.out_layer(last_hs_proj)

        # ========== 输出字典 ==========
        res = {
            # 原始特征 (用于重构损失)
            'origin_l': proj_x_l,
            'origin_v': proj_x_v,
            'origin_a': proj_x_a,
            # s/c特征 (用于正交/重构损失)
            's_l': s_l,
            's_v': s_v,
            's_a': s_a,
            'c_l': c_l_ucm,
            'c_v': c_v_ucm,
            'c_a': c_a_ucm,
            # 重构特征
            's_l_r': s_l_r,
            's_v_r': s_v_r,
            's_a_r': s_a_r,
            'recon_l': recon_l_perm,
            'recon_v': recon_v_perm,
            'recon_a': recon_a_perm,
            # c对齐特征
            'c_l_sim': c_l_sim,
            'c_v_sim': c_v_sim,
            'c_a_sim': c_a_sim,
            # 预测logits
            'logits_l_hetero': logits_l_high,
            'logits_v_hetero': logits_v_high,
            'logits_a_hetero': logits_a_high,
            'logits_c': logits_c,
            'output_logit': output,
            # CMDA-Net辅助损失
            'vicreg_loss': vicreg_loss,
            'vicreg_components': vicreg_components,
            'ot_loss': ot_loss,
            'gates': gates,
            'gate_entropy': gate_entropy,
        }
        return res
