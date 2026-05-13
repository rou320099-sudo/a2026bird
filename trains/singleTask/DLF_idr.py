"""
IDR 训练循环: Interact-Decompose-Refine 的训练逻辑
=================================================
与原DLF训练循环对比:
- 删除VICReg/OT/重构/s_sr/GateEntropy等6项辅助损失
- 仅保留3项: L_task(main+c+s) + L_orth
- 删除EMA编码器 (IDR无重构验证)
- 新增gate值监控 (诊断解耦质量)
- 新增特征范数/余弦相似度监控 (诊断数据流健康度)

损失函数:
L = 2.0 × L_task(output) + 0.5 × L_task(logits_c) + 0.3 × L_task(logits_s)
    + orth_weight × L_orth (可选, 渐进式解耦)
"""

import logging
import math
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from ..utils import MetricsTop, dict_to_str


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
    """L1 Loss with Label Smoothing for regression tasks."""
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        if self.smoothing > 0 and self.training:
            target = target * (1.0 - self.smoothing)
        return nn.functional.l1_loss(pred, target)


class DLF_IDR():
    def __init__(self, args):
        self.args = args
        label_smoothing = 0.05  # 统一0.05, 回归任务0.1太强(标签偏移0.3)
        self.criterion = LabelSmoothingL1Loss(smoothing=label_smoothing)
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()

    def _build_optimizer(self, model):
        """构建差分学习率优化器: BERT低学习率+部分冻结, 其余正常学习率"""
        bert_lr = getattr(self.args, 'bert_learning_rate', 2e-5)
        base_lr = self.args.learning_rate
        freeze_bert_layers = getattr(self.args, 'freeze_bert_layers', 9)
        weight_decay = getattr(self.args, 'weight_decay', 0.01)

        bert_params = []
        non_bert_params = []
        bert_frozen_count = 0

        if hasattr(model, 'text_model') and hasattr(model.text_model, 'model'):
            bert_model = model.text_model.model
            if freeze_bert_layers > 0:
                for i, layer in enumerate(bert_model.encoder.layer):
                    if i < freeze_bert_layers:
                        for param in layer.parameters():
                            param.requires_grad = False
                        bert_frozen_count += 1
                for param in bert_model.embeddings.parameters():
                    param.requires_grad = False
                logger.info(f"冻结BERT前{bert_frozen_count}层 + embeddings")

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
        logger.info(f"IDR优化器: 非BERT参数lr={base_lr}, BERT参数lr={bert_lr}, "
                    f"冻结BERT层={bert_frozen_count}, 非BERT参数数={len(non_bert_params)}, BERT参数数={len(bert_params)}")
        return optimizer

    def _build_scheduler(self, optimizer, dataloader, warmup_epochs=3, total_epochs=50):
        """构建Warmup+CosineDecay调度器"""
        warmup_epochs = 2 if self.args.dataset_name == 'mosei' else 3

        def warmup_cosine_decay(epoch):
            if epoch < warmup_epochs:
                return 0.1 + 0.9 * epoch / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=warmup_cosine_decay)
        logger.info(f"IDR调度器: Warmup+CosineDecay, warmup_epochs={warmup_epochs}")
        return scheduler

    def _get_orth_weight(self, epoch):
        """渐进式解耦: 正交正则权重随epoch增长 (从E1开始微弱约束)"""
        orth_base = getattr(self.args, 'idr_orth_weight', 0.05)
        if epoch <= 1:
            return 0.01  # 从E1就开始微弱正交约束, 防止早期s/c纠缠
        elif epoch <= 8:
            return 0.01 + (orth_base - 0.01) * (epoch - 1) / 7.0  # 线性增加
        else:
            return orth_base  # 固定

    def _compute_diagnostic_metrics(self, output):
        """计算诊断指标: 特征范数、s-c余弦相似度、特征方差"""
        diag = {}
        with torch.no_grad():
            # 特征范数
            for name in ['s_l', 's_v', 's_a', 'c']:
                feat = output[name]
                diag[f'{name}_norm'] = feat.norm(dim=-1).mean().item()
            
            # s-c余弦相似度 (应接近0表示正交)
            c_norm = nn.functional.normalize(output['c'][-1], dim=-1)
            for s_name in ['s_l', 's_v', 's_a']:
                cos = nn.functional.cosine_similarity(
                    output[s_name][-1], c_norm, dim=-1
                ).mean().item()
                diag[f'{s_name}_c_cos'] = cos
            
            # 特征方差 (应>0表示未坍缩)
            for name in ['s_l', 's_v', 's_a', 'c']:
                feat = output[name]
                diag[f'{name}_var'] = feat.var().item()
        
        return diag

    def do_train(self, model, dataloader, return_epoch_results=False):

        # 0: DLF_IDR model
        net = []
        net_DLF = model[0]
        net.append(net_DLF)
        model = net

        # 优化器
        optimizer = self._build_optimizer(model[0])
        max_epochs = self.args.early_stop * 6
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
        min_delta = getattr(self.args, 'early_stop_min_delta', 1e-4)

        while True:
            epochs += 1
            y_pred, y_true = [], []
            for mod in model:
                mod.train()

            train_loss = 0.0
            loss_task_sum = 0.0
            loss_orth_sum = 0.0
            loss_c_aux_sum = 0.0
            loss_s_aux_sum = 0.0
            loss_main_sum = 0.0

            # gate监控
            gate_l_sum = 0.0
            gate_v_sum = 0.0
            gate_a_sum = 0.0
            gate_count = 0
            
            # 诊断指标累加
            diag_sums = {}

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

                    # ========== 任务损失 ==========
                    loss_main = self.criterion(output['output_logit'], labels)
                    loss_c_aux = self.criterion(output['logits_c'], labels)
                    loss_s_aux = self.criterion(output['logits_s'], labels)

                    # 加权: 主输出2.0, c预测0.5, s预测0.3
                    loss_task = 2.0 * loss_main + 0.5 * loss_c_aux + 0.3 * loss_s_aux

                    # ========== 正交正则 (渐进式) ==========
                    orth_loss = output.get('orth_loss', 0)
                    orth_weight = self._get_orth_weight(epochs)
                    orth_val = orth_weight * orth_loss if isinstance(orth_loss, torch.Tensor) else 0

                    # ========== 总损失 ==========
                    combined_loss = loss_task + orth_val

                    # 监控
                    loss_task_sum += loss_task.item()
                    loss_main_sum += loss_main.item()
                    loss_orth_sum += orth_loss.item() if isinstance(orth_loss, torch.Tensor) else 0
                    loss_c_aux_sum += loss_c_aux.item()
                    loss_s_aux_sum += loss_s_aux.item()

                    # gate监控
                    gate_info = output.get('gate_info', {})
                    if gate_info:
                        gate_l_sum += gate_info.get('gate_l_mean', torch.tensor(0.0)).item()
                        gate_v_sum += gate_info.get('gate_v_mean', torch.tensor(0.0)).item()
                        gate_a_sum += gate_info.get('gate_a_mean', torch.tensor(0.0)).item()
                        gate_count += 1
                    
                    # 诊断指标 (每10个batch计算一次, 减少开销)
                    if gate_count % 10 == 1:
                        diag = self._compute_diagnostic_metrics(output)
                        for k, v in diag.items():
                            diag_sums[k] = diag_sums.get(k, 0.0) + v

                    combined_loss.backward()

                    # 梯度裁剪
                    if self.args.grad_clip != -1.0:
                        params = list(model[0].parameters())
                        nn.utils.clip_grad_norm_(params, self.args.grad_clip)

                    train_loss += combined_loss.item()

                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())
                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    optimizer.step()

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)

            n_batches = len(dataloader['train'])
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN-(IDR) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"task: {round(loss_task_sum / n_batches, 4)} "
                f"main: {round(loss_main_sum / n_batches, 4)} "
                f"c_aux: {round(loss_c_aux_sum / n_batches, 4)} "
                f"s_aux: {round(loss_s_aux_sum / n_batches, 4)} "
                f"orth(w={round(orth_weight, 4)}): {round(loss_orth_sum / n_batches, 4)} "
                f"{dict_to_str(train_results)}"
            )

            # gate值日志
            if gate_count > 0:
                logger.info(
                    f"   Decompose Gate - l: {round(gate_l_sum / gate_count, 4)} "
                    f"v: {round(gate_v_sum / gate_count, 4)} "
                    f"a: {round(gate_a_sum / gate_count, 4)} "
                    f"(0=特有为主, 1=共享为主)"
                )
            
            # 诊断日志 (特征健康度)
            if diag_sums:
                n_diag = max(1, gate_count // 10)
                diag_avg = {k: round(v / n_diag, 4) for k, v in diag_sums.items()}
                logger.info(
                    f"   Diagnostics - "
                    f"s_norm(l/v/a): {diag_avg.get('s_l_norm',0):.2f}/{diag_avg.get('s_v_norm',0):.2f}/{diag_avg.get('s_a_norm',0):.2f} "
                    f"c_norm: {diag_avg.get('c_norm',0):.2f} "
                    f"s-c_cos(l/v/a): {diag_avg.get('s_l_c_cos',0):.3f}/{diag_avg.get('s_v_c_cos',0):.3f}/{diag_avg.get('s_a_c_cos',0):.3f} "
                    f"s_var(l/v/a): {diag_avg.get('s_l_var',0):.4f}/{diag_avg.get('s_v_var',0):.4f}/{diag_avg.get('s_a_var',0):.4f} "
                    f"c_var: {diag_avg.get('c_var',0):.4f}"
                )

            # validation
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step()
            # P1: gate温度退火: 从1.0逐步降到0.5 (前期柔和, 后期果断)
            if hasattr(model[0], 'residual_decomposition') and hasattr(model[0].residual_decomposition, 'gate_temperature'):
                progress = min(1.0, epochs / max(1, max_epochs * 0.8))
                new_temp = 1.0 - 0.5 * progress  # 1.0 → 0.5
                model[0].residual_decomposition.gate_temperature.fill_(new_temp)
            # save each epoch model
            torch.save(model[0].state_dict(), './pt/' + str(self.args.dataset_name) + '_idr_' + str(epochs) + '.pth')
            # save best model
            isBetter = cur_valid <= (best_valid - min_delta) if min_or_max == 'min' else cur_valid >= (best_valid + min_delta)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                model_save_path = './pt/DLF_IDR' + str(self.args.dataset_name) + '.pth'
                torch.save(model[0].state_dict(), model_save_path)

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
                test_results = self.do_test(model, dataloader['test'], mode="TEST")
                epoch_results['test'].append(test_results)
            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False):

        model.eval()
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
        logger.info(f"{mode}-(IDR) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results
