"""
IDR V5 训练循环: Interact-Decompose-Fuse 的训练逻辑
=====================================================
V3→V5关键改进 (方案B):
B1. 标量Gate (3个Parameter) + 去LayerNorm → gate梯度信号更强
B2. 语言引导交互 (l-self + v←l + a←l + 共享FFN)
B3. 门控融合 (标量门控替代MHA, 71K→31K)

损失函数:
L = 2.0 × L_task(output) + 0.3 × L_task(logits_c) + 0.2 × L_task(logits_s)
    + orth_weight × L_orth (渐进式, |cos|版)
    + recon_weight × L_recon (恒为0, V5无需重建约束)
"""

import logging
import math
import copy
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
        label_smoothing = getattr(args, 'idr_label_smoothing', 0.1)
        self.criterion = LabelSmoothingL1Loss(smoothing=label_smoothing)
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()

    def _build_optimizer(self, model):
        """V5: 差分学习率 — 标量gate(gate_raw_)用更小lr, 其余正常"""
        bert_lr = getattr(self.args, 'bert_learning_rate', 2e-5)
        base_lr = self.args.learning_rate
        gate_lr = base_lr * 0.3  # gate需要更小lr做精细调整
        freeze_bert_layers = getattr(self.args, 'freeze_bert_layers', 9)
        weight_decay = getattr(self.args, 'weight_decay', 0.05)

        bert_params = []
        gate_params = []
        other_params = []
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
                elif 'gate_raw_' in name:
                    gate_params.append(param)
                else:
                    other_params.append(param)
        else:
            other_params = list(filter(lambda p: p.requires_grad, model.parameters()))

        param_groups = [
            {'params': other_params, 'lr': base_lr, 'weight_decay': weight_decay},
            {'params': gate_params, 'lr': gate_lr, 'weight_decay': weight_decay},
        ]
        if bert_params:
            param_groups.append({'params': bert_params, 'lr': bert_lr, 'weight_decay': 0.01})

        optimizer = optim.Adam(param_groups)
        logger.info(f"V5优化器: other_lr={base_lr}, gate_lr={gate_lr}, bert_lr={bert_lr}, "
                    f"冻结BERT层={bert_frozen_count}, other参数={len(other_params)}, "
                    f"gate参数={len(gate_params)}, BERT参数={len(bert_params)}")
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
        logger.info(f"V5调度器: Warmup+CosineDecay, warmup_epochs={warmup_epochs}")
        return scheduler

    def _get_orth_weight(self, epoch):
        """V5: 渐进式正交 — Stage1不使用, Stage2逐步引入"""
        orth_base = getattr(self.args, 'idr_orth_weight', 0.1)
        warmup_epochs = getattr(self.args, 'idr_orth_warmup', 3)
        if epoch <= warmup_epochs:
            return 0.0  # Stage1: 不使用正交正则, 让交互先学好
        else:
            # Stage2: 线性增长到orth_base
            progress = min(1.0, (epoch - warmup_epochs) / 5.0)
            return orth_base * progress

    def _compute_diagnostic_metrics(self, output):
        """计算诊断指标: 特征范数、s-c余弦相似度、特征方差"""
        diag = {}
        with torch.no_grad():
            for name in ['s_l', 's_v', 's_a', 'c']:
                feat = output[name]
                diag[f'{name}_norm'] = feat.norm(dim=-1).mean().item()
            
            c_norm = nn.functional.normalize(output['c'][-1], dim=-1)
            for s_name in ['s_l', 's_v', 's_a']:
                cos = nn.functional.cosine_similarity(
                    output[s_name][-1], c_norm, dim=-1
                ).mean().item()
                diag[f'{s_name}_c_cos'] = cos
            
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

        # V5: SWA EMA设置
        use_swa = getattr(self.args, 'idr_use_swa', True)
        swa_start = getattr(self.args, 'idr_swa_start', 5)
        swa_decay = getattr(self.args, 'idr_swa_decay', 0.99)
        swa_model = None
        swa_n = 0
        if use_swa:
            swa_model = copy.deepcopy(model[0])
            swa_model.eval()
            for p in swa_model.parameters():
                p.requires_grad = False
            logger.info(f"V5 SWA-EMA: 启用, 从Epoch {swa_start}开始, decay={swa_decay}")

        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {
                'train': [],
                'valid': [],
                'test': []
            }
        # 双tracking: 同时追踪best-Corr和best-Loss
        best_val_corr = -1.0
        best_val_loss = 1e8
        best_epoch_corr = 0
        best_epoch_loss = 0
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
            loss_recon_sum = 0.0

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
                    # V5: broken Mixup只混合特征不混合标签, 无需特殊处理
                    loss_main = self.criterion(output['output_logit'], labels)
                    loss_c_aux = self.criterion(output['logits_c'], labels)
                    loss_s_aux = self.criterion(output['logits_s'], labels)

                    loss_task = 2.0 * loss_main + 0.3 * loss_c_aux + 0.2 * loss_s_aux

                    # ========== 正交正则 (|cos|版, 渐进式) ==========
                    orth_loss = output.get('orth_loss', 0)
                    orth_weight = self._get_orth_weight(epochs)
                    orth_val = orth_weight * orth_loss if isinstance(orth_loss, torch.Tensor) else 0

                    # ========== 重建约束 (V3.1: gate·c + s ≈ h) ==========
                    recon_loss = output.get('recon_loss', 0)
                    recon_weight = getattr(self.args, 'idr_recon_weight', 0.3)
                    recon_val = recon_weight * recon_loss if isinstance(recon_loss, torch.Tensor) else 0

                    # ========== 总损失 ==========
                    combined_loss = loss_task + orth_val + recon_val

                    # 监控
                    loss_task_sum += loss_task.item()
                    loss_main_sum += loss_main.item()
                    loss_orth_sum += orth_loss.item() if isinstance(orth_loss, torch.Tensor) else 0
                    loss_c_aux_sum += loss_c_aux.item()
                    loss_s_aux_sum += loss_s_aux.item()
                    loss_recon_sum += recon_loss.item() if isinstance(recon_loss, torch.Tensor) else 0

                    # gate监控
                    gate_info = output.get('gate_info', {})
                    if gate_info:
                        gate_l_sum += gate_info.get('gate_l_mean', torch.tensor(0.0)).item()
                        gate_v_sum += gate_info.get('gate_v_mean', torch.tensor(0.0)).item()
                        gate_a_sum += gate_info.get('gate_a_mean', torch.tensor(0.0)).item()
                        gate_count += 1
                    
                    # 诊断指标 (每10个batch计算一次)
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

            # V5: SWA-EMA更新 (指数移动平均, 近期epoch权重更大)
            if use_swa and epochs >= swa_start:
                with torch.no_grad():
                    swa_n += 1
                    for swa_p, model_p in zip(swa_model.parameters(), model[0].parameters()):
                        swa_p.data.mul_(swa_decay).add_(model_p.data, alpha=1.0 - swa_decay)

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)

            n_batches = len(dataloader['train'])
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN-(IDR-V5) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"task: {round(loss_task_sum / n_batches, 4)} "
                f"main: {round(loss_main_sum / n_batches, 4)} "
                f"c_aux: {round(loss_c_aux_sum / n_batches, 4)} "
                f"s_aux: {round(loss_s_aux_sum / n_batches, 4)} "
                f"orth(w={round(orth_weight, 4)}): {round(loss_orth_sum / n_batches, 4)} "
                f"recon(w={round(recon_weight, 4)}): {round(loss_recon_sum / n_batches, 4)} "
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

            # save each epoch model
            torch.save(model[0].state_dict(), './pt/' + str(self.args.dataset_name) + '_idr_' + str(epochs) + '.pth')

            # 双tracking: 分别追踪best-Corr和best-Loss
            val_corr = val_results.get('Corr', -1.0)
            val_loss = val_results.get('Loss', 1e8)
            if val_corr > best_val_corr:
                best_val_corr = val_corr
                best_epoch_corr = epochs
                torch.save(model[0].state_dict(), f'./pt/DLF_IDR_{self.args.dataset_name}_best_corr.pth')
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch_loss = epochs
                torch.save(model[0].state_dict(), f'./pt/DLF_IDR_{self.args.dataset_name}_best_loss.pth')

            # save best model (KeyEval指标, 用于early stop)
            isBetter = cur_valid <= (best_valid - min_delta) if min_or_max == 'min' else cur_valid >= (best_valid + min_delta)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                model_save_path = './pt/DLF_IDR' + str(self.args.dataset_name) + '.pth'
                torch.save(model[0].state_dict(), model_save_path)
                # 同步保存SWA模型
                if use_swa and swa_n > 0:
                    swa_save_path = './pt/DLF_IDR' + str(self.args.dataset_name) + '_swa.pth'
                    torch.save(swa_model.state_dict(), swa_save_path)

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
                test_results = self.do_test(model, dataloader['test'], mode="TEST")
                epoch_results['test'].append(test_results)
            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                logger.info(f"V5 Early Stop: KeyEval={self.args.KeyEval}, "
                           f"best_epoch={best_epoch}, best_val={best_valid:.4f}, "
                           f"best_corr_epoch={best_epoch_corr}, best_loss_epoch={best_epoch_loss}")

                # 1) CUR-TEST: 当前模型(参考, 可能已过拟合)
                cur_test_results = self.do_test(model[0], dataloader['test'], mode="CUR-TEST")

                # 2) BEST-Corr-TEST: 加载VAL-Corr最优checkpoint
                best_corr_path = f'./pt/DLF_IDR_{self.args.dataset_name}_best_corr.pth'
                logger.info(f"V5: 加载best-Corr模型(epoch={best_epoch_corr}, val_corr={best_val_corr:.4f})")
                model[0].load_state_dict(torch.load(best_corr_path, map_location=self.args.device, weights_only=True))
                best_corr_test = self.do_test(model[0], dataloader['test'], mode="BEST-Corr-TEST")

                # 3) BEST-Loss-TEST: 加载VAL-Loss最优checkpoint
                best_loss_path = f'./pt/DLF_IDR_{self.args.dataset_name}_best_loss.pth'
                logger.info(f"V5: 加载best-Loss模型(epoch={best_epoch_loss}, val_loss={best_val_loss:.4f})")
                model[0].load_state_dict(torch.load(best_loss_path, map_location=self.args.device, weights_only=True))
                best_loss_test = self.do_test(model[0], dataloader['test'], mode="BEST-Loss-TEST")

                # 4) SWA-TEST: EMA权重平均模型 (主要结果)
                if use_swa and swa_n > 0:
                    logger.info(f"V5 SWA-EMA: swa_n={swa_n}, decay={swa_decay}")
                    swa_test_results = self.do_test(swa_model, dataloader['test'], mode="SWA-TEST")
                else:
                    swa_test_results = cur_test_results

                # 返回SWA结果(主要)用于run.py保存CSV
                if return_epoch_results:
                    return epoch_results
                return swa_test_results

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
        logger.info(f"{mode}-(IDR-V5) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results
