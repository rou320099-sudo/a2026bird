import logging
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from utils import MetricsTop, dict_to_str
from .HingeLoss import HingeLoss


logger = logging.getLogger('MMSA')

class MSE(nn.Module):
    def __init__(self):
        super(MSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, -pred)
        n = torch.numel(diffs.data)
        mse = torch.sum(diffs.pow(2)) / n
        return mse

class LabelSmoothingL1Loss(nn.Module):
    """L1 Loss with Label Smoothing for regression tasks.
    防止模型对训练标签过度自信，缓解过拟合。
    对MOSI(1284样本)效果显著，对MOSEI(16326样本)可选。
    """
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        # 标签平滑：target向0收缩smoothing比例
        # MOSI标签范围[-3,3]，向0收缩=减小绝对值，防止模型追求极端预测
        if self.smoothing > 0 and self.training:
            target = target * (1.0 - self.smoothing)
        return nn.functional.l1_loss(pred, target)

class DLF():
    def __init__(self, args):
        self.args = args
        # Label Smoothing: MOSI(小数据集)用0.1，MOSEI(大数据集)用0.05
        label_smoothing = 0.1 if args.dataset_name == 'mosi' else 0.05
        self.criterion = LabelSmoothingL1Loss(smoothing=label_smoothing)           
        self.cosine = nn.CosineEmbeddingLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()
        self.sim_loss = HingeLoss()

    def _build_optimizer(self, model):
        """构建差分学习率优化器：BERT低学习率+部分冻结，其余正常学习率"""
        # BERT差分学习率
        bert_lr = getattr(self.args, 'bert_learning_rate', 2e-5)
        base_lr = self.args.learning_rate
        freeze_bert_layers = getattr(self.args, 'freeze_bert_layers', 8)
        weight_decay = getattr(self.args, 'weight_decay', 0.01)

        bert_params = []
        non_bert_params = []
        bert_frozen_count = 0

        if hasattr(model, 'text_model') and hasattr(model.text_model, 'model'):
            bert_model = model.text_model.model
            # 冻结BERT前N层
            if freeze_bert_layers > 0:
                for i, layer in enumerate(bert_model.encoder.layer):
                    if i < freeze_bert_layers:
                        for param in layer.parameters():
                            param.requires_grad = False
                        bert_frozen_count += 1
                # 冻结embedding层
                for param in bert_model.embeddings.parameters():
                    param.requires_grad = False
                logger.info(f"冻结BERT前{bert_frozen_count}层 + embeddings")

            # 分组BERT参数和非BERT参数
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if 'text_model' in name:
                    bert_params.append(param)
                else:
                    non_bert_params.append(param)
        else:
            non_bert_params = list(filter(lambda p: p.requires_grad, model.parameters()))

        param_groups = [
            {'params': non_bert_params, 'lr': base_lr, 'weight_decay': weight_decay},
        ]
        if bert_params:
            param_groups.append({'params': bert_params, 'lr': bert_lr, 'weight_decay': 0.01})

        optimizer = optim.Adam(param_groups)
        logger.info(f"优化器: 非BERT参数lr={base_lr}, BERT参数lr={bert_lr}, "
                    f"冻结BERT层={bert_frozen_count}, 非BERT参数数={len(non_bert_params)}, BERT参数数={len(bert_params)}")
        return optimizer

    def _swap_ema_weights(self, model, ema_state):
        """临时替换模型参数为EMA参数，返回原始参数用于恢复"""
        orig_state = {}
        for name, param in model.named_parameters():
            if name in ema_state:
                orig_state[name] = param.data.clone()
                param.data.copy_(ema_state[name])
        return orig_state

    def _restore_weights(self, model, orig_state):
        for name, param in model.named_parameters():
            if name in orig_state:
                param.data.copy_(orig_state[name])

    def _build_scheduler(self, optimizer, dataloader, warmup_epochs=3, total_epochs=50):
        """构建Warmup+CosineDecay调度器，替代ReduceLROnPlateau
        
        优势：
        1. Warmup阶段防止初期大梯度破坏预训练权重
        2. CosineDecay平滑降低学习率，比Plateau更可预测
        3. 周期性重启(WarmRestarts)帮助跳出局部最优
        
        对MOSEI(大数据集)：warmup 2 epochs足够
        对MOSI(小数据集)：warmup 3 epochs更稳妥
        """
        warmup_epochs = 2 if self.args.dataset_name == 'mosei' else 3
        
        def warmup_cosine_decay(epoch):
            if epoch < warmup_epochs:
                # 线性warmup: 0.1 -> 1.0
                return 0.1 + 0.9 * epoch / warmup_epochs
            else:
                # 余弦衰减到0.01
                progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))
        
        scheduler = LambdaLR(optimizer, lr_lambda=warmup_cosine_decay)
        logger.info(f"调度器: Warmup+CosineDecay, warmup_epochs={warmup_epochs}")
        return scheduler

    def _loss_weights(self):
        return {
            'recon': getattr(self.args, 'loss_recon_weight', 0.2),
            'specific': getattr(self.args, 'loss_s_sr_weight', 0.1),
            'sim': getattr(self.args, 'loss_sim_weight', 0.02),
            'orth': getattr(self.args, 'loss_orth_weight', 0.01),
            'sdc': getattr(self.args, 'loss_sdc_weight', 0.02),
            'sia': getattr(self.args, 'loss_sia_weight', 0.05),
            'dqf': getattr(self.args, 'loss_quality_uncertainty_weight', 0.02),
            'ta_homo': getattr(self.args, 'loss_ta_homogeneity_weight', 0.03),
        }

    def _log_model_switches(self, model):
        logger.info(
            "模块开关: use_cg_mi_fusion=%s, use_mi_constraint=%s, "
            "use_token_alignment=%s, use_causal_gate_fusion=%s, "
            "use_dynamic_quality_fusion=%s, use_text_vision_complement_gate=%s, "
            "use_dynamic_dominant_routing_fusion=%s, use_dynamic_modality_graph_fusion=%s, "
            "use_affective_semantic_token_fusion=%s, use_two_stage_denoise_complement=%s, "
            "use_core_lfa_upgrade=%s",
            getattr(model, 'use_cg_mi_fusion', None),
            getattr(model, 'use_mi_constraint', None),
            getattr(model, 'use_token_alignment', None),
            getattr(model, 'use_causal_gate_fusion', None),
            getattr(model, 'use_dynamic_quality_fusion', None),
            getattr(model, 'use_text_vision_complement_gate', None),
            getattr(model, 'use_dynamic_dominant_routing_fusion', None),
            getattr(model, 'use_dynamic_modality_graph_fusion', None),
            getattr(model, 'use_affective_semantic_token_fusion', None),
            getattr(model, 'use_two_stage_denoise_complement', None),
            getattr(model, 'use_core_lfa_upgrade', None),
        )

    def _pool_sequence(self, feature):
        if feature.dim() == 3:
            return feature.mean(dim=0)
        return feature

    def _pair_infonce_loss(self, left, right, temperature):
        left = F.normalize(left, dim=1)
        right = F.normalize(right, dim=1)
        logits = torch.matmul(left, right.t()) / temperature
        labels = torch.arange(left.size(0), device=left.device)
        return 0.5 * (
            F.cross_entropy(logits, labels) +
            F.cross_entropy(logits.t(), labels)
        )

    def _decorrelation_loss(self, specific, common):
        specific = self._pool_sequence(specific)
        common = self._pool_sequence(common)
        specific = F.normalize(specific - specific.mean(dim=0, keepdim=True), dim=1)
        common = F.normalize(common - common.mean(dim=0, keepdim=True), dim=1)
        corr = torch.matmul(specific.t(), common) / max(1, specific.size(0))
        return corr.pow(2).mean()

    def _stable_disentangle_loss(self, output):
        temperature = getattr(self.args, 'sdc_temperature', 0.2)
        shared_weight = getattr(self.args, 'sdc_shared_weight', 1.0)
        specific_weight = getattr(self.args, 'sdc_specific_weight', 0.5)

        shared_loss = (
            self._pair_infonce_loss(output['c_l_sim'], output['c_v_sim'], temperature) +
            self._pair_infonce_loss(output['c_l_sim'], output['c_a_sim'], temperature) +
            self._pair_infonce_loss(output['c_v_sim'], output['c_a_sim'], temperature)
        ) / 3.0
        specific_loss = (
            self._decorrelation_loss(output['s_l'], output['c_l']) +
            self._decorrelation_loss(output['s_v'], output['c_v']) +
            self._decorrelation_loss(output['s_a'], output['c_a'])
        ) / 3.0
        return shared_weight * shared_loss + specific_weight * specific_loss

    def _sentiment_intensity_loss(self, pred, target):
        label_scale = getattr(self.args, 'sia_label_scale', 3.0)
        intensity_alpha = getattr(self.args, 'sia_intensity_alpha', 0.5)
        polarity_weight = getattr(self.args, 'sia_polarity_weight', 0.5)
        polarity_margin = getattr(self.args, 'sia_polarity_margin', 0.1)
        polarity_threshold = getattr(self.args, 'sia_polarity_threshold', 0.1)

        intensity = torch.clamp(target.abs() / label_scale, min=0.0, max=1.0)
        weighted_mae = ((1.0 + intensity_alpha * intensity) * torch.abs(pred - target)).mean()

        polarity_mask = (target.abs() > polarity_threshold).float()
        polarity_sign = torch.sign(target)
        polarity_penalty = F.relu(polarity_margin - pred * polarity_sign) * polarity_mask
        polarity_loss = polarity_penalty.sum() / polarity_mask.sum().clamp_min(1.0)

        return weighted_mae + polarity_weight * polarity_loss

    def _quality_uncertainty_loss(self, output, labels):
        if 'quality_weights' not in output:
            return output['output_logit'].new_tensor(0.0)

        temperature = getattr(self.args, 'quality_uncertainty_temperature', 0.5)
        logits = torch.cat(
            [
                output['logits_l_hetero'],
                output['logits_v_hetero'],
                output['logits_a_hetero'],
                output['logits_c'],
            ],
            dim=-1,
        )
        with torch.no_grad():
            errors = torch.abs(logits - labels)
            target_weights = F.softmax(-errors / max(temperature, 1e-6), dim=-1)

        quality_weights = output['quality_weights'].clamp_min(1e-8)
        return F.kl_div(torch.log(quality_weights), target_weights, reduction='batchmean')

    def _text_audio_homogeneity_loss(self, output):
        temperature = getattr(self.args, 'ta_homogeneity_temperature', 0.2)
        cosine_loss = 1.0 - F.cosine_similarity(
            output['c_l_sim'],
            output['c_a_sim'],
            dim=-1,
        ).mean()
        contrastive_loss = self._pair_infonce_loss(
            output['c_l_sim'],
            output['c_a_sim'],
            temperature,
        )
        contrastive_weight = getattr(self.args, 'ta_homogeneity_contrastive_weight', 0.5)
        return cosine_loss + contrastive_weight * contrastive_loss

    def do_train(self, model, dataloader, return_epoch_results=False):

        # 0: DLF model
        net = []
        net_DLF = model[0]
        net.append(net_DLF)    
        model = net

        # 使用差分学习率优化器
        optimizer = self._build_optimizer(model[0])
        # Warmup+CosineDecay替代ReduceLROnPlateau
        # 估算最大epoch数(早停前的理论上限)
        max_epochs = getattr(self.args, 'max_epochs', self.args.early_stop * 6)
        scheduler = self._build_scheduler(optimizer, dataloader, total_epochs=max_epochs)

        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {
                'train': [],
                'valid': [],
                'test': []
            }
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0
        # 早停最小改善阈值：改善幅度小于此值不算有效，防止微幅波动刷新计数器
        min_delta = getattr(self.args, 'early_stop_min_delta', 1e-4)

        # EMA 权重平滑 (decay=0.999 接近常用值)
        ema_decay = 0.999
        ema_state = {name: param.data.clone() for name, param in model[0].named_parameters() if param.requires_grad}
        loss_weights = self._loss_weights()
        self._log_model_switches(model[0])
        logger.info(
            "损失权重: recon=%s, specific=%s, sim=%s, orth=%s",
            loss_weights['recon'],
            loss_weights['specific'],
            loss_weights['sim'],
            loss_weights['orth'],
        )
        logger.info(
            "Stable disentangle: enabled=%s, weight=%s, shared=%s, specific=%s, temperature=%s",
            getattr(self.args, 'use_stable_disentangle_loss', False),
            loss_weights['sdc'],
            getattr(self.args, 'sdc_shared_weight', 1.0),
            getattr(self.args, 'sdc_specific_weight', 0.5),
            getattr(self.args, 'sdc_temperature', 0.2),
        )
        logger.info(
            "Sentiment intensity: enabled=%s, weight=%s, alpha=%s, polarity_weight=%s, margin=%s",
            getattr(self.args, 'use_sentiment_intensity_loss', False),
            loss_weights['sia'],
            getattr(self.args, 'sia_intensity_alpha', 0.5),
            getattr(self.args, 'sia_polarity_weight', 0.5),
            getattr(self.args, 'sia_polarity_margin', 0.1),
        )
        logger.info(
            "Dynamic quality fusion: enabled=%s, dropout=%s, dropout_prob=%s, "
            "residual_alpha=%s, quality_loss=%s, quality_loss_weight=%s",
            getattr(self.args, 'use_dynamic_quality_fusion', False),
            getattr(self.args, 'dqf_modality_dropout', False),
            getattr(self.args, 'dqf_modality_dropout_prob', 0.0),
            getattr(self.args, 'dqf_residual_alpha', 1.0),
            getattr(self.args, 'use_quality_uncertainty_loss', False),
            loss_weights['dqf'],
        )
        logger.info(
            "F4 pair-aware: ta_homogeneity=%s, ta_weight=%s, tv_complement=%s, tv_alpha=%s",
            getattr(self.args, 'use_text_audio_homogeneity_loss', False),
            loss_weights['ta_homo'],
            getattr(self.args, 'use_text_vision_complement_gate', False),
            getattr(self.args, 'tv_complement_alpha', 0.2),
        )
        logger.info(
            "F5 dominant routing: enabled=%s, temperature=%s, text_prior=%s, dropout=%s",
            getattr(self.args, 'use_dynamic_dominant_routing_fusion', False),
            getattr(self.args, 'ddrf_temperature', 0.7),
            getattr(self.args, 'ddrf_text_prior', 0.0),
            getattr(self.args, 'ddrf_dropout', 0.1),
        )
        logger.info(
            "F6 modality graph: enabled=%s, layers=%s, hidden=%s, dropout=%s, disagreement_scale=%s",
            getattr(self.args, 'use_dynamic_modality_graph_fusion', False),
            getattr(self.args, 'dmgf_num_layers', 2),
            getattr(self.args, 'dmgf_hidden_dim', 50),
            getattr(self.args, 'dmgf_dropout', 0.1),
            getattr(self.args, 'dmgf_disagreement_scale', 0.3),
        )
        logger.info(
            "F7 affective semantic token: enabled=%s, tokens=%s, heads=%s, hidden=%s, "
            "dropout=%s, residual_alpha=%s",
            getattr(self.args, 'use_affective_semantic_token_fusion', False),
            getattr(self.args, 'astf_num_tokens', 4),
            getattr(self.args, 'astf_num_heads', 5),
            getattr(self.args, 'astf_hidden_dim', 50),
            getattr(self.args, 'astf_dropout', 0.1),
            getattr(self.args, 'astf_residual_alpha', 0.8),
        )
        logger.info(
            "F8 two-stage denoise-complement: enabled=%s, heads=%s, hidden=%s, "
            "dropout=%s, denoise_alpha=%s, complement_alpha=%s",
            getattr(self.args, 'use_two_stage_denoise_complement', False),
            getattr(self.args, 'tdc_num_heads', 5),
            getattr(self.args, 'tdc_hidden_dim', 50),
            getattr(self.args, 'tdc_dropout', 0.1),
            getattr(self.args, 'tdc_denoise_alpha', 0.5),
            getattr(self.args, 'tdc_complement_alpha', 0.5),
        )
        logger.info(
            "F10 core LFA upgrade: enabled=%s, heads=%s, hidden=%s, dropout=%s, "
            "text_alpha=%s, nonverbal_alpha=%s",
            getattr(self.args, 'use_core_lfa_upgrade', False),
            getattr(self.args, 'clfa_num_heads', 5),
            getattr(self.args, 'clfa_hidden_dim', 50),
            getattr(self.args, 'clfa_dropout', 0.1),
            getattr(self.args, 'clfa_text_alpha', 0.5),
            getattr(self.args, 'clfa_nonverbal_alpha', 0.8),
        )
        
        while True:
            epochs += 1
            y_pred, y_true = [], []
            for mod in model:
                mod.train()
            self.criterion.train()
              

            train_loss = 0.0
            left_epochs = self.args.update_epochs
            with tqdm(dataloader['train']) as td:
                for batch_data in td:

                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)


                   
                    output = model[0](text, audio, vision) 

                    # task loss
                    loss_task_all = self.criterion(output['output_logit'], labels)
                    
                    loss_task_l_hetero = self.criterion(output['logits_l_hetero'], labels)  
                    loss_task_v_hetero = self.criterion(output['logits_v_hetero'], labels)
                    loss_task_a_hetero = self.criterion(output['logits_a_hetero'], labels)
                    loss_task_c = self.criterion(output['logits_c'], labels)
                    
                    # total MSA loss L_msa (重平衡：语言权重3x→1x)
                    loss_task = 1* (1 * loss_task_all + 1*loss_task_c  + 1 * loss_task_l_hetero + 1*loss_task_v_hetero + 1*loss_task_a_hetero)
                    
                    # reconstruction loss L_r
                    loss_recon_l = self.MSE(output['recon_l'], output['origin_l'])
                    loss_recon_v = self.MSE(output['recon_v'], output['origin_v'])
                    loss_recon_a = self.MSE(output['recon_a'], output['origin_a'])
                    loss_recon = loss_recon_l + loss_recon_v + loss_recon_a

                    # specific loss L_s 
                    loss_sl_slr = self.MSE(output['s_l'].permute(1, 2, 0), output['s_l_r'])
                    loss_sv_slv = self.MSE(output['s_v'].permute(1, 2, 0), output['s_v_r'])
                    loss_sa_sla = self.MSE(output['s_a'].permute(1, 2, 0), output['s_a_r'])
                    loss_s_sr = loss_sl_slr + loss_sv_slv + loss_sa_sla

                    # ort loss L_o (将被MI损失替代)
                    if self.args.dataset_name == 'mosi':
                        num = 50
                    elif self.args.dataset_name == 'mosei':
                        num = 10

                    cosine_similarity_s_c_l = self.cosine(output['s_l'].reshape(-1, num), output['c_l'].reshape(-1, num), torch.tensor([-1], device=self.args.device))
                    cosine_similarity_s_c_v = self.cosine(output['s_v'].reshape(-1, num), output['c_v'].reshape(-1, num), torch.tensor([-1], device=self.args.device))
                    cosine_similarity_s_c_a = self.cosine(output['s_a'].reshape(-1, num), output['c_a'].reshape(-1, num), torch.tensor([-1], device=self.args.device))

                    loss_ort = cosine_similarity_s_c_l + cosine_similarity_s_c_v + cosine_similarity_s_c_a

                    # triplet margin loss L_m
                    c_l, c_v, c_a = output['c_l_sim'], output['c_v_sim'], output['c_a_sim']
                    ids, feats = [], []
                    for i in range(labels.size(0)):
                        feats.append(c_l[i].view(1, -1))
                        feats.append(c_v[i].view(1, -1))
                        feats.append(c_a[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                        ids.append(labels[i].view(1, -1))
                    feats = torch.cat(feats, dim=0)
                    ids = torch.cat(ids, dim=0)
                    loss_sim = self.sim_loss(ids, feats)

                    # overall loss L_DLF
                    # 第一轮回退: loss_sim 保持轻量，避免压制主任务回归。
                    loss_sdc = (
                        self._stable_disentangle_loss(output)
                        if getattr(self.args, 'use_stable_disentangle_loss', False)
                        else output['output_logit'].new_tensor(0.0)
                    )
                    loss_sia = (
                        self._sentiment_intensity_loss(output['output_logit'], labels)
                        if getattr(self.args, 'use_sentiment_intensity_loss', False)
                        else output['output_logit'].new_tensor(0.0)
                    )
                    loss_dqf = (
                        self._quality_uncertainty_loss(output, labels)
                        if getattr(self.args, 'use_quality_uncertainty_loss', False)
                        else output['output_logit'].new_tensor(0.0)
                    )
                    loss_ta_homo = (
                        self._text_audio_homogeneity_loss(output)
                        if getattr(self.args, 'use_text_audio_homogeneity_loss', False)
                        else output['output_logit'].new_tensor(0.0)
                    )
                    combined_loss = (
                        loss_task
                        + loss_weights['recon'] * loss_recon
                        + loss_weights['specific'] * loss_s_sr
                        + loss_weights['sim'] * loss_sim
                        + loss_weights['orth'] * loss_ort
                        + loss_weights['sdc'] * loss_sdc
                        + loss_weights['sia'] * loss_sia
                        + loss_weights['dqf'] * loss_dqf
                        + loss_weights['ta_homo'] * loss_ta_homo
                    )
                
                    combined_loss.backward()


                    if self.args.grad_clip != -1.0:
                        params = list(model[0].parameters())  
                                 
                        nn.utils.clip_grad_value_(params, self.args.grad_clip)

                    train_loss += combined_loss.item()
                    

                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())
                    if not left_epochs:
                        optimizer.step()
                        # EMA update
                        for name, param in model[0].named_parameters():
                            if param.requires_grad and name in ema_state:
                                ema_state[name] = ema_decay * ema_state[name] + (1 - ema_decay) * param.data
                        left_epochs = self.args.update_epochs


            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN -({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"{dict_to_str(train_results)}"
            )
            # validation
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step()  # Warmup+CosineDecay: 基于epoch调整，不需要传val_loss
            # save each epoch model
            os.makedirs(self.args['model_save_dir'], exist_ok=True)
            ckpt_path = os.path.join(self.args['model_save_dir'], f"{self.args.dataset_name}_{epochs}.pth")
            torch.save(model[0].state_dict(), ckpt_path)
            # save best model (使用EMA权重)
            isBetter = cur_valid <= (best_valid - min_delta) if min_or_max == 'min' else cur_valid >= (best_valid + min_delta)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                # 直接保存正常权重，避免EMA衰减过高导致随机初始化权重污染
                torch.save(model[0].state_dict(), self.args['model_save_path'])
                logger.info(
                    "BEST checkpoint updated: epoch=%s, %s=%s, path=%s, test=%s",
                    best_epoch,
                    self.args.KeyEval,
                    round(best_valid, 4),
                    self.args['model_save_path'],
                    dict_to_str(test_results),
                )

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
                test_results = self.do_test(model, dataloader['test'], mode="TEST")
                epoch_results['test'].append(test_results)
            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                logger.info(
                    "Early stop: best_epoch=%s, best_%s=%s, checkpoint=%s",
                    best_epoch,
                    self.args.KeyEval,
                    round(best_valid, 4),
                    self.args['model_save_path'],
                )
                return epoch_results if return_epoch_results else None
            if epochs >= max_epochs:
                logger.info(
                    "Max epochs reached: max_epochs=%s, best_epoch=%s, best_%s=%s, checkpoint=%s",
                    max_epochs,
                    best_epoch,
                    self.args.KeyEval,
                    round(best_valid, 4),
                    self.args['model_save_path'],
                )
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False):

        model.eval()
        criterion_was_training = self.criterion.training
        self.criterion.eval()
        y_pred, y_true = [], []

        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)
                    output = model(text, audio, vision)
                    loss = self.criterion(output['output_logit'], labels)
                    eval_loss += loss.item()
                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        if criterion_was_training:
            self.criterion.train()

        return eval_results
