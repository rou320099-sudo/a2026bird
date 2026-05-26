import logging
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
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
        if getattr(args, 'use_original_dlf_training', False):
            self.criterion = nn.L1Loss()
        else:
            label_smoothing = 0.1 if args.dataset_name == 'mosi' else 0.05
            self.criterion = LabelSmoothingL1Loss(smoothing=label_smoothing)
        self.cosine = nn.CosineEmbeddingLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()
        self.sim_loss = HingeLoss()

    def _build_optimizer(self, model):
        if getattr(self.args, 'use_original_dlf_training', False):
            logger.info("Optimizer: original DLF Adam, lr=%s", self.args.learning_rate)
            return optim.Adam(model.parameters(), lr=self.args.learning_rate)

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
        if getattr(self.args, 'use_original_dlf_training', False):
            scheduler = ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=0.5,
                patience=self.args.patience,
                verbose=True,
            )
            logger.info(
                "Scheduler: original DLF ReduceLROnPlateau, factor=0.5, patience=%s",
                self.args.patience,
            )
            return scheduler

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
        original_dlf = getattr(self.args, 'use_original_dlf_training', False)
        return {
            'recon': getattr(self.args, 'loss_recon_weight', 0.1 if original_dlf else 0.2),
            'specific': getattr(self.args, 'loss_s_sr_weight', 0.1),
            'sim': getattr(self.args, 'loss_sim_weight', 0.01 if original_dlf else 0.02),
            'orth': getattr(self.args, 'loss_orth_weight', 0.01),
            'conflict': getattr(self.args, 'loss_conflict_weight', 0.01),
            'reliability': getattr(self.args, 'loss_reliability_weight', 0.02),
            'evidence': getattr(self.args, 'loss_evidence_weight', 0.1),
            'route_entropy': getattr(self.args, 'loss_route_entropy_weight', 0.003),
            'polarity': getattr(self.args, 'loss_polarity_weight', 0.03),
            'early_conflict': getattr(self.args, 'loss_early_conflict_weight', 0.01),
            'early_disentangle': getattr(self.args, 'loss_early_disentangle_weight', 0.005),
            'graph_reliability': getattr(self.args, 'loss_graph_reliability_weight', 0.02),
            'edge_reliability': getattr(self.args, 'loss_edge_reliability_weight', 0.0),
            'edge_polarity': getattr(self.args, 'loss_edge_polarity_weight', 0.0),
            'edge_diversity': getattr(self.args, 'loss_edge_diversity_weight', 0.0),
        }

    def _polarity_loss(self, pred, labels):
        non_zero_mask = labels.ne(0).view(-1)
        if not torch.any(non_zero_mask):
            return torch.tensor(0.0, device=labels.device)
        pred = pred.view(-1)[non_zero_mask]
        targets = (labels.view(-1)[non_zero_mask] > 0).float()
        return F.binary_cross_entropy_with_logits(pred, targets)

    def _task_loss_weights(self):
        original_dlf = getattr(self.args, 'use_original_dlf_training', False)
        return {
            'all': getattr(self.args, 'loss_task_all_weight', 1.0),
            'c': getattr(self.args, 'loss_task_c_weight', 1.0),
            'l': getattr(self.args, 'loss_task_l_hetero_weight', 3.0 if original_dlf else 1.0),
            'v': getattr(self.args, 'loss_task_v_hetero_weight', 1.0),
            'a': getattr(self.args, 'loss_task_a_hetero_weight', 1.0),
        }

    def _evidence_loss_ramp(self, epoch):
        warmup_epochs = max(getattr(self.args, 'evidence_loss_warmup_epochs', 0), 0)
        ramp_epochs = max(getattr(self.args, 'evidence_loss_ramp_epochs', 0), 0)
        start_scale = getattr(self.args, 'evidence_loss_start_scale', 0.0)
        if epoch <= warmup_epochs:
            return start_scale
        if ramp_epochs == 0:
            return 1.0
        progress = min(max((epoch - warmup_epochs) / ramp_epochs, 0.0), 1.0)
        return start_scale + (1.0 - start_scale) * progress

    def _validation_composite_score(self, results):
        return (
            getattr(self.args, 'checkpoint_acc7_weight', 0.25) * results.get('Acc_7', 0.0)
            + getattr(self.args, 'checkpoint_acc5_weight', 0.15) * results.get('Acc_5', 0.0)
            + getattr(self.args, 'checkpoint_acc2_weight', 0.25) * results.get('Acc_2', 0.0)
            + getattr(self.args, 'checkpoint_f1_weight', 0.25) * results.get('F1_score', 0.0)
            + getattr(self.args, 'checkpoint_corr_weight', 0.10) * results.get('Corr', 0.0)
            - getattr(self.args, 'checkpoint_mae_weight', 0.10) * results.get('MAE', 0.0)
            - getattr(self.args, 'checkpoint_loss_weight', 0.05) * results.get('Loss', 0.0)
        )

    def _compact_diagnostic_metrics(self, metrics):
        keys = [
            'evidence_loss_scale',
            'early_evidence_weight_l_mean',
            'early_evidence_weight_v_mean',
            'early_evidence_weight_a_mean',
            'early_evidence_entropy_mean',
            'graph_edge_diversity_mean',
            'early_s_drift_l_mean',
            'early_s_drift_v_mean',
            'early_s_drift_a_mean',
            'early_c_drift_l_mean',
            'early_c_drift_v_mean',
            'early_c_drift_a_mean',
            'early_shared_residual_l_mean',
            'early_shared_residual_v_mean',
            'early_shared_residual_a_mean',
            'early_specific_residual_l_mean',
            'early_specific_residual_v_mean',
            'early_specific_residual_a_mean',
            'graph_reliability_loss',
            'edge_reliability_loss',
            'edge_polarity_loss',
            'evidence_loss',
            'polarity_loss',
            'evidence_drift_mean',
        ]
        return {key: metrics[key] for key in keys if key in metrics}

    def _log_model_switches(self, model):
        logger.info(
            "F switches: use_token_alignment=%s, use_core_lfa_upgrade=%s, "
            "use_evidence_conflict=%s, use_text_prior_evidence_graph=%s",
            getattr(model, 'use_token_alignment', None),
            getattr(model, 'use_core_lfa_upgrade', None),
            getattr(model, 'use_evidence_conflict', None),
            getattr(model, 'use_text_prior_evidence_graph', None),
        )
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
        best_loss, best_loss_epoch = 1e8, 0
        best_composite, best_composite_epoch = -1e8, 0
        checkpoint_strategy = getattr(self.args, 'checkpoint_strategy', 'loss')
        loss_checkpoint_path = getattr(self.args, 'model_save_path_loss', self.args['model_save_path'])
        composite_checkpoint_path = getattr(self.args, 'model_save_path_composite', self.args['model_save_path'])
        # 早停最小改善阈值：改善幅度小于此值不算有效，防止微幅波动刷新计数器
        min_delta = getattr(self.args, 'early_stop_min_delta', 1e-4)

        # EMA 权重平滑 (decay=0.999 接近常用值)
        ema_decay = 0.999
        ema_state = {name: param.data.clone() for name, param in model[0].named_parameters() if param.requires_grad}
        loss_weights = self._loss_weights()
        task_loss_weights = self._task_loss_weights()
        self._log_model_switches(model[0])
        logger.info(
            "Training strategy: use_original_dlf_training=%s, criterion=%s",
            getattr(self.args, 'use_original_dlf_training', False),
            self.criterion.__class__.__name__,
        )
        logger.info(
            "Checkpoint strategy: strategy=%s, best_loss_path=%s, best_composite_path=%s",
            checkpoint_strategy,
            loss_checkpoint_path,
            composite_checkpoint_path,
        )
        logger.info(
            "损失权重: recon=%s, specific=%s, sim=%s, orth=%s",
            loss_weights['recon'],
            loss_weights['specific'],
            loss_weights['sim'],
            loss_weights['orth'],
        )
        logger.info(
            "Evidence conflict weights: conflict=%s, reliability=%s, evidence=%s, "
            "route_entropy=%s, polarity=%s, early_conflict=%s, early_disentangle=%s, "
            "graph_reliability=%s, edge_reliability=%s, edge_polarity=%s, edge_diversity=%s",
            loss_weights['conflict'],
            loss_weights['reliability'],
            loss_weights['evidence'],
            loss_weights['route_entropy'],
            loss_weights['polarity'],
            loss_weights['early_conflict'],
            loss_weights['early_disentangle'],
            loss_weights['graph_reliability'],
            loss_weights['edge_reliability'],
            loss_weights['edge_polarity'],
            loss_weights['edge_diversity'],
        )
        logger.info(
            "Task loss weights: all=%s, c=%s, l_hetero=%s, v_hetero=%s, a_hetero=%s",
            task_loss_weights['all'],
            task_loss_weights['c'],
            task_loss_weights['l'],
            task_loss_weights['v'],
            task_loss_weights['a'],
        )
        logger.info(
            "Evidence loss ramp: warmup_epochs=%s, ramp_epochs=%s, start_scale=%s",
            getattr(self.args, 'evidence_loss_warmup_epochs', 0),
            getattr(self.args, 'evidence_loss_ramp_epochs', 0),
            getattr(self.args, 'evidence_loss_start_scale', 0.0),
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
            evidence_loss_scale = self._evidence_loss_ramp(epochs)
            y_pred, y_true = [], []
            for mod in model:
                mod.train()
            self.criterion.train()
              

            train_loss = 0.0
            conflict_metric_sums = {}
            conflict_metric_count = 0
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
                    loss_task = (
                        task_loss_weights['all'] * loss_task_all
                        + task_loss_weights['c'] * loss_task_c
                        + task_loss_weights['l'] * loss_task_l_hetero
                        + task_loss_weights['v'] * loss_task_v_hetero
                        + task_loss_weights['a'] * loss_task_a_hetero
                    )
                    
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

                    loss_conflict = torch.tensor(0.0, device=self.args.device)
                    loss_reliability = torch.tensor(0.0, device=self.args.device)
                    loss_evidence = torch.tensor(0.0, device=self.args.device)
                    loss_route_entropy = torch.tensor(0.0, device=self.args.device)
                    loss_early_conflict = torch.tensor(0.0, device=self.args.device)
                    loss_early_disentangle = torch.tensor(0.0, device=self.args.device)
                    loss_graph_reliability = torch.tensor(0.0, device=self.args.device)
                    loss_edge_reliability = torch.tensor(0.0, device=self.args.device)
                    loss_edge_polarity = torch.tensor(0.0, device=self.args.device)
                    loss_edge_diversity = torch.tensor(0.0, device=self.args.device)
                    loss_polarity = self._polarity_loss(output['output_logit'], labels)
                    if output.get('logits_evidence') is not None:
                        loss_evidence = self.criterion(output['logits_evidence'], labels)
                        loss_polarity = loss_polarity + self._polarity_loss(output['logits_evidence'], labels)
                    early_stats = output.get('early_evidence_stats', None)
                    if early_stats is not None:
                        loss_early_conflict = (
                            F.mse_loss(early_stats['early_conflict_la'], early_stats['early_conflict_target_la'])
                            + F.mse_loss(early_stats['early_conflict_lv'], early_stats['early_conflict_target_lv'])
                            + F.mse_loss(early_stats['early_conflict_av'], early_stats['early_conflict_target_av'])
                        )
                        if 'graph_support_la' in early_stats:
                            loss_early_conflict = loss_early_conflict + (
                                F.mse_loss(early_stats['graph_support_la'], 1.0 - early_stats['early_conflict_target_la'])
                                + F.mse_loss(early_stats['graph_support_lv'], 1.0 - early_stats['early_conflict_target_lv'])
                                + F.mse_loss(early_stats['graph_support_av'], 1.0 - early_stats['early_conflict_target_av'])
                            )
                        loss_early_disentangle = (
                            early_stats['early_shared_consistency'].mean()
                            + early_stats['early_specific_separation'].mean()
                        )
                        if 'graph_evidence_weights' in early_stats:
                            error_l = torch.abs(output['logits_l_hetero'] - labels)
                            error_v = torch.abs(output['logits_v_hetero'] - labels)
                            error_a = torch.abs(output['logits_a_hetero'] - labels)
                            graph_target_logits = -torch.cat([error_l, error_v, error_a], dim=-1) / max(
                                getattr(self.args, 'graph_target_temperature', 0.8),
                                1e-6,
                            )
                            graph_reliability_target = F.softmax(graph_target_logits, dim=-1).detach()
                            loss_graph_reliability = F.kl_div(
                                torch.log(early_stats['graph_evidence_weights'] + 1e-8),
                                graph_reliability_target,
                                reduction='batchmean',
                            )
                            if 'graph_edge_supports' in early_stats:
                                edge_target_temperature = max(
                                    getattr(self.args, 'edge_target_temperature', 1.0),
                                    1e-6,
                                )
                                edge_target_la = torch.exp(-0.5 * (error_l + error_a) / edge_target_temperature)
                                edge_target_lv = torch.exp(-0.5 * (error_l + error_v) / edge_target_temperature)
                                edge_target_av = torch.exp(-0.5 * (error_a + error_v) / edge_target_temperature)
                                edge_reliability_target = torch.cat(
                                    [edge_target_la, edge_target_lv, edge_target_av],
                                    dim=-1,
                                ).detach()
                                loss_edge_reliability = F.mse_loss(
                                    early_stats['graph_edge_supports'],
                                    edge_reliability_target,
                                )

                                polarity_temperature = max(
                                    getattr(self.args, 'edge_polarity_temperature', 1.0),
                                    1e-6,
                                )
                                prob_l = torch.sigmoid(output['logits_l_hetero'] / polarity_temperature)
                                prob_v = torch.sigmoid(output['logits_v_hetero'] / polarity_temperature)
                                prob_a = torch.sigmoid(output['logits_a_hetero'] / polarity_temperature)
                                polarity_agree_la = (1.0 - torch.abs(prob_l - prob_a)).detach()
                                polarity_agree_lv = (1.0 - torch.abs(prob_l - prob_v)).detach()
                                polarity_agree_av = (1.0 - torch.abs(prob_a - prob_v)).detach()
                                edge_polarity_target = torch.cat(
                                    [polarity_agree_la, polarity_agree_lv, polarity_agree_av],
                                    dim=-1,
                                )
                                loss_edge_polarity = (
                                    F.mse_loss(early_stats['graph_edge_supports'], edge_polarity_target)
                                    + F.mse_loss(
                                        early_stats['graph_edge_conflicts'],
                                        1.0 - edge_polarity_target,
                                    )
                                )

                                edge_diversity_margin = getattr(self.args, 'edge_diversity_margin', 0.035)
                                loss_edge_diversity = F.relu(
                                    edge_diversity_margin - early_stats['graph_edge_diversity']
                                ).mean()
                        with torch.no_grad():
                            for key in [
                                'early_conflict_la',
                                'early_conflict_lv',
                                'early_conflict_av',
                                'early_shared_gate_l',
                                'early_shared_gate_v',
                                'early_shared_gate_a',
                                'early_specific_gate_l',
                                'early_specific_gate_v',
                                'early_specific_gate_a',
                                'early_enhance_gate_l',
                                'early_enhance_gate_v',
                                'early_enhance_gate_a',
                                'early_shared_residual_l',
                                'early_shared_residual_v',
                                'early_shared_residual_a',
                                'early_specific_residual_l',
                                'early_specific_residual_v',
                                'early_specific_residual_a',
                                'early_evidence_weight_l',
                                'early_evidence_weight_v',
                                'early_evidence_weight_a',
                                'early_evidence_entropy',
                                'early_s_drift_l',
                                'early_s_drift_v',
                                'early_s_drift_a',
                                'early_c_drift_l',
                                'early_c_drift_v',
                                'early_c_drift_a',
                                'graph_support_la',
                                'graph_support_lv',
                                'graph_support_av',
                                'graph_conflict_la',
                                'graph_conflict_lv',
                                'graph_conflict_av',
                                'graph_relation_l',
                                'graph_relation_v',
                                'graph_relation_a',
                                'graph_text_audio_gate',
                                'graph_text_vision_gate',
                                'graph_text_nonverbal_gate',
                                'graph_edge_diversity',
                            ]:
                                if key not in early_stats:
                                    continue
                                values = early_stats[key].detach()
                                mean_key = f'{key}_mean'
                                std_key = f'{key}_std'
                                conflict_metric_sums[mean_key] = (
                                    conflict_metric_sums.get(mean_key, 0.0)
                                    + values.mean().item()
                                )
                                conflict_metric_sums[std_key] = (
                                    conflict_metric_sums.get(std_key, 0.0)
                                    + values.std(unbiased=False).item()
                                )
                            conflict_metric_sums['early_conflict_loss'] = (
                                conflict_metric_sums.get('early_conflict_loss', 0.0)
                                + loss_early_conflict.detach().item()
                            )
                            conflict_metric_sums['early_disentangle_loss'] = (
                                conflict_metric_sums.get('early_disentangle_loss', 0.0)
                                + loss_early_disentangle.detach().item()
                            )
                            conflict_metric_sums['graph_reliability_loss'] = (
                                conflict_metric_sums.get('graph_reliability_loss', 0.0)
                                + loss_graph_reliability.detach().item()
                            )
                            conflict_metric_sums['edge_reliability_loss'] = (
                                conflict_metric_sums.get('edge_reliability_loss', 0.0)
                                + loss_edge_reliability.detach().item()
                            )
                            conflict_metric_sums['edge_polarity_loss'] = (
                                conflict_metric_sums.get('edge_polarity_loss', 0.0)
                                + loss_edge_polarity.detach().item()
                            )
                            conflict_metric_sums['edge_diversity_loss'] = (
                                conflict_metric_sums.get('edge_diversity_loss', 0.0)
                                + loss_edge_diversity.detach().item()
                            )
                            if 'graph_edge_supports' in early_stats and 'graph_evidence_weights' in early_stats:
                                target_means = {
                                    'edge_target_la_mean': edge_reliability_target[:, 0].mean().item(),
                                    'edge_target_lv_mean': edge_reliability_target[:, 1].mean().item(),
                                    'edge_target_av_mean': edge_reliability_target[:, 2].mean().item(),
                                    'polarity_agree_la_mean': edge_polarity_target[:, 0].mean().item(),
                                    'polarity_agree_lv_mean': edge_polarity_target[:, 1].mean().item(),
                                    'polarity_agree_av_mean': edge_polarity_target[:, 2].mean().item(),
                                }
                                for key, value in target_means.items():
                                    conflict_metric_sums[key] = conflict_metric_sums.get(key, 0.0) + value
                    conflict_stats = output.get('conflict_stats', None)
                    if conflict_stats is not None:
                        loss_conflict = (
                            F.mse_loss(conflict_stats['conflict_la'], conflict_stats['conflict_target_la'])
                            + F.mse_loss(conflict_stats['conflict_lv'], conflict_stats['conflict_target_lv'])
                            + F.mse_loss(conflict_stats['conflict_av'], conflict_stats['conflict_target_av'])
                        )
                        loss_reliability = F.kl_div(
                            torch.log(conflict_stats['evidence_weights'] + 1e-8),
                            conflict_stats['reliability_target'],
                            reduction='batchmean',
                        )
                        loss_route_entropy = conflict_stats['evidence_entropy'].mean()
                        with torch.no_grad():
                            for key in [
                                'conflict_la',
                                'conflict_lv',
                                'conflict_av',
                                'reliability_l',
                                'reliability_v',
                                'reliability_a',
                                'feature_drift_l',
                                'feature_drift_v',
                                'feature_drift_a',
                                'evidence_weight_l',
                                'evidence_weight_v',
                                'evidence_weight_a',
                                'reliability_target_l',
                                'reliability_target_v',
                                'reliability_target_a',
                                'evidence_entropy',
                                'evidence_drift',
                                'graph_route_prior_l',
                                'graph_route_prior_v',
                                'graph_route_prior_a',
                            ]:
                                if key not in conflict_stats:
                                    continue
                                values = conflict_stats[key].detach()
                                mean_key = f'{key}_mean'
                                std_key = f'{key}_std'
                                conflict_metric_sums[mean_key] = (
                                    conflict_metric_sums.get(mean_key, 0.0)
                                    + values.mean().item()
                                )
                                conflict_metric_sums[std_key] = (
                                    conflict_metric_sums.get(std_key, 0.0)
                                    + values.std(unbiased=False).item()
                                )
                            conflict_metric_sums['conflict_loss'] = (
                                conflict_metric_sums.get('conflict_loss', 0.0)
                                + loss_conflict.detach().item()
                            )
                            conflict_metric_sums['reliability_loss'] = (
                                conflict_metric_sums.get('reliability_loss', 0.0)
                                + loss_reliability.detach().item()
                            )
                            conflict_metric_sums['evidence_loss'] = (
                                conflict_metric_sums.get('evidence_loss', 0.0)
                                + loss_evidence.detach().item()
                            )
                            conflict_metric_sums['route_entropy_loss'] = (
                                conflict_metric_sums.get('route_entropy_loss', 0.0)
                                + loss_route_entropy.detach().item()
                            )
                            conflict_metric_sums['polarity_loss'] = (
                                conflict_metric_sums.get('polarity_loss', 0.0)
                                + loss_polarity.detach().item()
                            )
                            conflict_metric_count += 1

                    # overall loss L_DLF
                    # 第一轮回退: loss_sim 保持轻量，避免压制主任务回归。
                    combined_loss = (
                        loss_task
                        + loss_weights['recon'] * loss_recon
                        + loss_weights['specific'] * loss_s_sr
                        + loss_weights['sim'] * loss_sim
                        + loss_weights['orth'] * loss_ort
                        + evidence_loss_scale * loss_weights['conflict'] * loss_conflict
                        + evidence_loss_scale * loss_weights['reliability'] * loss_reliability
                        + evidence_loss_scale * loss_weights['evidence'] * loss_evidence
                        + evidence_loss_scale * loss_weights['route_entropy'] * loss_route_entropy
                        + evidence_loss_scale * loss_weights['polarity'] * loss_polarity
                        + evidence_loss_scale * loss_weights['early_conflict'] * loss_early_conflict
                        + evidence_loss_scale * loss_weights['early_disentangle'] * loss_early_disentangle
                        + evidence_loss_scale * loss_weights['graph_reliability'] * loss_graph_reliability
                        + evidence_loss_scale * loss_weights['edge_reliability'] * loss_edge_reliability
                        + evidence_loss_scale * loss_weights['edge_polarity'] * loss_edge_polarity
                        + evidence_loss_scale * loss_weights['edge_diversity'] * loss_edge_diversity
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
            if conflict_metric_count:
                averaged_conflict_metrics = {
                    key: round(value / conflict_metric_count, 4)
                    for key, value in conflict_metric_sums.items()
                }
                averaged_conflict_metrics['evidence_loss_scale'] = round(evidence_loss_scale, 4)
                if getattr(self.args, 'diagnostic_log_mode', 'compact') == 'compact':
                    averaged_conflict_metrics = self._compact_diagnostic_metrics(averaged_conflict_metrics)
                logger.info("Evidence conflict diagnostics: %s", dict_to_str(averaged_conflict_metrics))
            # validation
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid = val_results[self.args.KeyEval]
            if getattr(self.args, 'use_original_dlf_training', False):
                scheduler.step(val_results["Loss"])
            else:
                scheduler.step()  # Warmup+CosineDecay: epoch-based schedule.
            # save each epoch model
            os.makedirs(self.args['model_save_dir'], exist_ok=True)
            if getattr(self.args, 'save_epoch_checkpoints', True):
                ckpt_path = os.path.join(self.args['model_save_dir'], f"{self.args.dataset_name}_{epochs}.pth")
                torch.save(model[0].state_dict(), ckpt_path)
            # save best model (使用EMA权重)
            isBetter = cur_valid <= (best_valid - min_delta) if min_or_max == 'min' else cur_valid >= (best_valid + min_delta)
            if isBetter:
                best_valid = cur_valid
                if checkpoint_strategy != 'composite':
                    best_epoch = epochs
                # 直接保存正常权重，避免EMA衰减过高导致随机初始化权重污染
                torch.save(model[0].state_dict(), loss_checkpoint_path)
                logger.info(
                    "BEST-LOSS checkpoint updated: epoch=%s, %s=%s, path=%s, test=%s",
                    epochs,
                    self.args.KeyEval,
                    round(best_valid, 4),
                    loss_checkpoint_path,
                    dict_to_str(test_results),
                )
            composite_score = self._validation_composite_score(val_results)
            is_best_composite = composite_score >= (best_composite + min_delta)
            if is_best_composite:
                best_composite, best_composite_epoch = composite_score, epochs
                torch.save(model[0].state_dict(), composite_checkpoint_path)
                if checkpoint_strategy == 'composite':
                    best_epoch = best_composite_epoch
                logger.info(
                    "BEST-COMPOSITE checkpoint updated: epoch=%s, val_composite=%s, path=%s, val=%s, test=%s",
                    best_composite_epoch,
                    round(best_composite, 4),
                    composite_checkpoint_path,
                    dict_to_str(val_results),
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
