"""
LCEF 训练循环: Language-Centric Enhancement Fusion
==================================================
完全替代 IDR V6 训练逻辑。

Run 5 激进改进 (基于知识库 M2CL/DLF/MOC):
- 新增跨模态对比对齐损失 (contrastive_loss) — 主动拉近 rel_l/rel_v/rel_a
- 调度器切换: ReduceLROnPlateau → CosineAnnealingWarmRestarts
- SWA 起始: E15→E10

损失函数:
L = 2.5*L_main + 0.3*L_aux
    + orth_weight*L_disen_orth + recon_weight*L_disen_recon
    + contrast_weight*L_contrastive
"""

import logging
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm
from ..utils import MetricsTop, dict_to_str
from .model.idr_modules import cross_modal_contrastive_loss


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
        label_smoothing = getattr(args, 'idr_label_smoothing', 0.05)
        self.criterion = LabelSmoothingL1Loss(smoothing=label_smoothing)
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()

    def _build_optimizer(self, model):
        """LCEF: 简化为两组学习率 (无gate参数组)"""
        bert_lr = getattr(self.args, 'bert_learning_rate', 2e-5)
        base_lr = self.args.learning_rate
        freeze_bert_layers = getattr(self.args, 'freeze_bert_layers', 9)
        weight_decay = getattr(self.args, 'weight_decay', 0.05)

        bert_params = []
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
                else:
                    other_params.append(param)
        else:
            other_params = list(filter(lambda p: p.requires_grad, model.parameters()))

        param_groups = [
            {'params': other_params, 'lr': base_lr, 'weight_decay': weight_decay},
        ]
        if bert_params:
            param_groups.append({'params': bert_params, 'lr': bert_lr, 'weight_decay': 0.01})

        optimizer = optim.Adam(param_groups)
        logger.info(f"LCEF优化器: base_lr={base_lr}, bert_lr={bert_lr}, "
                    f"冻结BERT层={bert_frozen_count}, "
                    f"other参数={len(other_params)}, BERT参数={len(bert_params)}")
        return optimizer

    def _build_scheduler(self, optimizer):
        """CosineAnnealingWarmRestarts: 周期性重启, 更充分探索loss landscape"""
        T_0 = getattr(self.args, 'idr_cosine_T0', 10)
        T_mult = getattr(self.args, 'idr_cosine_Tmult', 2)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_mult, eta_min=1e-6
        )
        logger.info(f"LCEF调度器: CosineAnnealingWarmRestarts (T_0={T_0}, T_mult={T_mult})")
        return scheduler

    def _get_orth_weight(self, epoch):
        """渐进式正交: 前 warmup_epochs 不使用, 之后线性增长"""
        orth_base = getattr(self.args, 'idr_orth_weight', 0.1)
        warmup_epochs = getattr(self.args, 'idr_orth_warmup', 3)
        if epoch <= warmup_epochs:
            return 0.0
        else:
            progress = min(1.0, (epoch - warmup_epochs) / 5.0)
            return orth_base * progress

    def _compute_diagnostic_metrics(self, output):
        """诊断指标: rel/irr特征范数、正交余弦、特征方差"""
        diag = {}
        with torch.no_grad():
            # rel 特征范数 (替代旧 s_norm)
            for name in ['rel_l', 'rel_v', 'rel_a']:
                if name in output:
                    feat = output[name]
                    diag[f'{name}_norm'] = feat.norm(dim=-1).mean().item()

            # irr 特征范数
            for name in ['irr_l', 'irr_v', 'irr_a']:
                if name in output:
                    feat = output[name]
                    diag[f'{name}_norm'] = feat.norm(dim=-1).mean().item()

            # h 特征范数 (交互后特征)
            for name in ['h_l', 'h_v', 'h_a']:
                feat = output[name]
                diag[f'{name}_norm'] = feat.norm(dim=-1).mean().item()

            # rel-irr 余弦相似度 (解耦正交性)
            for m in ['l', 'v', 'a']:
                rel = output[f'rel_{m}'][-1]
                irr = output[f'irr_{m}'][-1]
                cos = nn.functional.cosine_similarity(rel, irr, dim=-1).mean().item()
                diag[f'rel_irr_cos_{m}'] = cos

            # 特征方差
            for name in ['rel_l', 'rel_v', 'rel_a', 'irr_l', 'irr_v', 'irr_a']:
                if name in output:
                    feat = output[name]
                    diag[f'{name}_var'] = feat.var().item()

        return diag

    def do_train(self, model, dataloader, return_epoch_results=False):

        net = []
        net_DLF = model[0]
        net.append(net_DLF)
        model = net

        optimizer = self._build_optimizer(model[0])
        scheduler = self._build_scheduler(optimizer)

        # SWA: 等权平均 (Run 5: E10起始, 确保不遗漏早期优质模型)
        use_swa = getattr(self.args, 'idr_use_swa', True)
        swa_start = getattr(self.args, 'idr_swa_start', 10)
        swa_model = None
        swa_n = 0
        if use_swa:
            swa_model = copy.deepcopy(model[0])
            swa_model.eval()
            for p in swa_model.parameters():
                p.requires_grad = False
            logger.info(f"SWA: 启用等权平均, 从Epoch {swa_start}开始")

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
            loss_main_sum = 0.0
            loss_aux_sum = 0.0
            loss_orth_sum = 0.0
            loss_recon_sum = 0.0
            loss_contrast_sum = 0.0

            # 诊断指标累加
            diag_sums = {}
            diag_count = 0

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

                    # ========== 任务损失 (LCEF简化版) ==========
                    loss_main = self.criterion(output['output_logit'], labels)
                    loss_aux = self.criterion(output['logits_c'], labels)

                    loss_task = 2.5 * loss_main + 0.3 * loss_aux

                    # ========== 解耦正交损失 (渐进式) ==========
                    orth_val_raw = output.get('orth_loss', 0)
                    orth_weight = self._get_orth_weight(epochs)
                    orth_val = orth_weight * orth_val_raw if isinstance(orth_val_raw, torch.Tensor) else 0

                    # ========== 解耦重构损失 ==========
                    recon_val_raw = output.get('recon_loss', 0)
                    recon_weight = getattr(self.args, 'idr_recon_weight', 0.3)
                    recon_val = recon_weight * recon_val_raw if isinstance(recon_val_raw, torch.Tensor) else 0

                    # ========== 跨模态对比对齐损失 (Run 5 新增, 知识库 M2CL/DLF) ==========
                    contrast_weight = getattr(self.args, 'idr_contrast_weight', 0.1)
                    contrast_temp = getattr(self.args, 'idr_contrast_temperature', 0.07)
                    if contrast_weight > 0:
                        contrast_val_raw = cross_modal_contrastive_loss(
                            output['rel_l'], output['rel_v'], output['rel_a'],
                            temperature=contrast_temp
                        )
                        contrast_val = contrast_weight * contrast_val_raw
                    else:
                        contrast_val_raw = torch.tensor(0.0, device=labels.device)
                        contrast_val = torch.tensor(0.0, device=labels.device)

                    # ========== 总损失 ==========
                    combined_loss = loss_task + orth_val + recon_val + contrast_val

                    # 监控
                    loss_main_sum += loss_main.item()
                    loss_aux_sum += loss_aux.item()
                    loss_orth_sum += orth_val_raw.item() if isinstance(orth_val_raw, torch.Tensor) else 0
                    loss_recon_sum += recon_val_raw.item() if isinstance(recon_val_raw, torch.Tensor) else 0
                    loss_contrast_sum += contrast_val_raw.item() if isinstance(contrast_val_raw, torch.Tensor) else 0

                    # 诊断指标 (每10个batch计算一次)
                    if diag_count % 10 == 0:
                        diag = self._compute_diagnostic_metrics(output)
                        for k, v in diag.items():
                            diag_sums[k] = diag_sums.get(k, 0.0) + v
                    diag_count += 1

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

            # SWA: 等权平均
            if use_swa and epochs >= swa_start:
                with torch.no_grad():
                    swa_n += 1
                    for swa_p, model_p in zip(swa_model.parameters(), model[0].parameters()):
                        swa_p.data.mul_(swa_n - 1).add_(model_p.data).div_(swa_n)

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)

            n_batches = len(dataloader['train'])
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN-(LCEF) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"main: {round(loss_main_sum / n_batches, 4)} "
                f"aux: {round(loss_aux_sum / n_batches, 4)} "
                f"orth(w={round(orth_weight, 4)}): {round(loss_orth_sum / max(1, n_batches), 4)} "
                f"recon: {round(loss_recon_sum / max(1, n_batches), 4)} "
                f"contrast(w={round(contrast_weight, 3)}): {round(loss_contrast_sum / max(1, n_batches), 4)} "
                f"{dict_to_str(train_results)}"
            )

            # 诊断日志 (特征健康度)
            if diag_sums:
                n_diag = max(1, diag_count // 10)
                diag_avg = {k: round(v / n_diag, 4) for k, v in diag_sums.items()}
                logger.info(
                    f"   Diagnostics - "
                    f"rel_norm(l/v/a): {diag_avg.get('rel_l_norm',0):.2f}/{diag_avg.get('rel_v_norm',0):.2f}/{diag_avg.get('rel_a_norm',0):.2f} "
                    f"irr_norm(l/v/a): {diag_avg.get('irr_l_norm',0):.2f}/{diag_avg.get('irr_v_norm',0):.2f}/{diag_avg.get('irr_a_norm',0):.2f} "
                    f"h_norm(l/v/a): {diag_avg.get('h_l_norm',0):.2f}/{diag_avg.get('h_v_norm',0):.2f}/{diag_avg.get('h_a_norm',0):.2f} "
                )
                logger.info(
                    f"   Orthogonality - "
                    f"rel-irr_cos(l/v/a): {diag_avg.get('rel_irr_cos_l',0):.3f}/{diag_avg.get('rel_irr_cos_v',0):.3f}/{diag_avg.get('rel_irr_cos_a',0):.3f} "
                    f"rel_var: {diag_avg.get('rel_l_var',0):.4f}/{diag_avg.get('rel_v_var',0):.4f}/{diag_avg.get('rel_a_var',0):.4f} "
                    f"irr_var: {diag_avg.get('irr_l_var',0):.4f}/{diag_avg.get('irr_v_var',0):.4f}/{diag_avg.get('irr_a_var',0):.4f}"
                )

            # validation
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step(epochs - 1)

            # save each epoch model
            torch.save(model[0].state_dict(), './pt/' + str(self.args.dataset_name) + '_idr_' + str(epochs) + '.pth')

            # save best model (覆盖式, 始终只保留一份)
            isBetter = cur_valid <= (best_valid - min_delta) if min_or_max == 'min' else cur_valid >= (best_valid + min_delta)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                best_model_path = './pt/DLF_IDR_' + str(self.args.dataset_name) + '_best.pth'
                torch.save(model[0].state_dict(), best_model_path)
                if use_swa and swa_n > 0:
                    swa_save_path = './pt/DLF_IDR' + str(self.args.dataset_name) + '_swa.pth'
                    torch.save(swa_model.state_dict(), swa_save_path)
                logger.info(f"   Best model updated: E{epochs}, Val_{self.args.KeyEval}={best_valid:.4f}")

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
                test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
                epoch_results['test'].append(test_results)

            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                logger.info(f"Early Stop: KeyEval={self.args.KeyEval}, "
                           f"best_epoch={best_epoch}, best_val={best_valid:.4f}")

                # ========== 归档best_epoch权重 (仅训练结束时存一份) ==========
                best_model_path = './pt/DLF_IDR_' + str(self.args.dataset_name) + '_best.pth'
                archive_path = './pt/DLF_IDR_' + str(self.args.dataset_name) + '_best_E' + str(best_epoch) + '.pth'
                import shutil
                shutil.copy(best_model_path, archive_path)
                logger.info(f"   Best model archived: {archive_path}")

                # ========== BEST-TEST: 加载best_epoch权重测试 ==========
                logger.info(f"BEST-TEST: loading best_epoch(E{best_epoch}) weights")
                best_state = torch.load(best_model_path, map_location=self.args.device)
                best_model = copy.deepcopy(model[0])
                best_model.load_state_dict(best_state)
                best_model.eval()
                best_results = self.do_test(best_model, dataloader['test'], mode="BEST-TEST")
                logger.info(f">> BEST-TEST(E{best_epoch}) results saved.")

                # ========== SWA-TEST ==========
                if use_swa and swa_n > 0:
                    logger.info(f"SWA: swa_n={swa_n} epochs (E{swa_start}-E{epochs}), equal-weight avg")
                    swa_results = self.do_test(swa_model, dataloader['test'], mode="SWA-TEST")
                else:
                    swa_results = None
                    logger.info(f"SWA not triggered (swa_start={swa_start}, swa_n={swa_n})")

                if return_epoch_results:
                    return epoch_results
                return best_results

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
        logger.info(f"{mode}-(LCEF) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results
