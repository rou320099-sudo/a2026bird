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
    """L1 Loss with Label Smoothing for regression tasks.
    防止模型对训练标签过度自信，缓解过拟合。
    对MOSI(1284样本)效果显著，对MOSEI(16326样本)可选。
    """
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        if self.smoothing > 0 and self.training:
            target = target * (1.0 - self.smoothing)
        return nn.functional.l1_loss(pred, target)

class DLF():
    def __init__(self, args):
        self.args = args
        # Label Smoothing: MOSI(小数据集)用0.1，MOSEI(大数据集)用0.05
        label_smoothing = 0.1 if args.dataset_name == 'mosi' else 0.05
        self.criterion = LabelSmoothingL1Loss(smoothing=label_smoothing)
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()

    def _build_optimizer(self, model):
        """构建差分学习率优化器：BERT低学习率+部分冻结，其余正常学习率"""
        bert_lr = getattr(self.args, 'bert_learning_rate', 2e-5)
        base_lr = self.args.learning_rate
        freeze_bert_layers = getattr(self.args, 'freeze_bert_layers', 8)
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
        logger.info(f"优化器: 非BERT参数lr={base_lr}, BERT参数lr={bert_lr}, "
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
        logger.info(f"调度器: Warmup+CosineDecay, warmup_epochs={warmup_epochs}")
        return scheduler

    def _init_ema_encoders(self, model, decay=0.999):
        """v3: 创建EMA编码器用于s_sr损失(替代detach)"""
        import copy
        self.ema_decay = decay
        if hasattr(model, 'encoder_s_l'):
            model.ema_encoder_s_l = copy.deepcopy(model.encoder_s_l)
            model.ema_encoder_s_v = copy.deepcopy(model.encoder_s_v)
            model.ema_encoder_s_a = copy.deepcopy(model.encoder_s_a)
            # EMA编码器不需要梯度
            for p in model.ema_encoder_s_l.parameters():
                p.requires_grad = False
            for p in model.ema_encoder_s_v.parameters():
                p.requires_grad = False
            for p in model.ema_encoder_s_a.parameters():
                p.requires_grad = False
            logger.info(f"EMA编码器已创建, decay={decay}")

    def _update_ema_encoders(self, model):
        """v3: 每个optimizer step后更新EMA编码器参数"""
        if not hasattr(model, 'ema_encoder_s_l'):
            return
        for ema_param, param in zip(model.ema_encoder_s_l.parameters(), model.encoder_s_l.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)
        for ema_param, param in zip(model.ema_encoder_s_v.parameters(), model.encoder_s_v.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)
        for ema_param, param in zip(model.ema_encoder_s_a.parameters(), model.encoder_s_a.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)

    def do_train(self, model, dataloader, return_epoch_results=False):

        # 0: DLF model
        net = []
        net_DLF = model[0]
        net.append(net_DLF)
        model = net

        # 使用差分学习率优化器
        optimizer = self._build_optimizer(model[0])
        max_epochs = self.args.early_stop * 6
        scheduler = self._build_scheduler(optimizer, dataloader, total_epochs=max_epochs)

        # v3: 创建EMA编码器(用于s_sr损失的稳定目标)
        self._init_ema_encoders(model[0])

        # v2: 辅助损失权重从config读取, 默认新值
        vicreg_weight = getattr(self.args, 'vicreg_loss_weight', 0.05)
        ot_weight = getattr(self.args, 'ot_loss_weight', 0.05)
        # v3: 熵正则化权重(鼓励gate差异化)
        gate_entropy_weight = getattr(self.args, 'gate_entropy_weight', 0.01)
        # v3: s_sr权重(从0.2降到0.1, 减少辅助损失主导)
        s_sr_weight = getattr(self.args, 's_sr_weight', 0.1)
        recon_weight = getattr(self.args, 'recon_weight', 0.3)
        logger.info(f"辅助损失权重: vicreg={vicreg_weight}, ot={ot_weight}, "
                    f"s_sr={s_sr_weight}, recon={recon_weight}, gate_entropy={gate_entropy_weight}")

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
            # v2: 扩展监控指标
            vicreg_loss_sum = 0.0
            vicreg_loss_count = 0
            ot_loss_sum = 0.0
            ot_loss_count = 0
            # VICReg分量监控
            var_s_sum = 0.0
            var_c_sum = 0.0
            cov_s_sum = 0.0
            cov_c_sum = 0.0
            cov_sc_sum = 0.0
            inv_cc_sum = 0.0
            # Gate值监控
            gate_l_sum = 0.0
            gate_v_sum = 0.0
            gate_a_sum = 0.0
            gate_c_sum = 0.0
            gate_count = 0
            # 损失分量监控
            loss_task_sum = 0.0
            loss_recon_sum = 0.0
            loss_s_sr_sum = 0.0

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

                    # ========== 任务损失 L_task (v2: 重新加权) ==========
                    loss_task_all = self.criterion(output['output_logit'], labels)
                    loss_task_l_hetero = self.criterion(output['logits_l_hetero'], labels)
                    loss_task_v_hetero = self.criterion(output['logits_v_hetero'], labels)
                    loss_task_a_hetero = self.criterion(output['logits_a_hetero'], labels)
                    loss_task_c = self.criterion(output['logits_c'], labels)

                    # v2: 主输出2.0, c预测0.5, s预测各0.3
                    loss_task = (2.0 * loss_task_all
                                 + 0.5 * loss_task_c
                                 + 0.3 * loss_task_l_hetero
                                 + 0.3 * loss_task_v_hetero
                                 + 0.3 * loss_task_a_hetero)

                    # ========== 重构损失 L_recon ==========
                    loss_recon_l = self.MSE(output['recon_l'], output['origin_l'])
                    loss_recon_v = self.MSE(output['recon_v'], output['origin_v'])
                    loss_recon_a = self.MSE(output['recon_a'], output['origin_a'])
                    loss_recon = loss_recon_l + loss_recon_v + loss_recon_a

                    # ========== 特有重构一致性 L_s ==========
                    loss_sl_slr = self.MSE(output['s_l'].permute(1, 2, 0), output['s_l_r'])
                    loss_sv_slv = self.MSE(output['s_v'].permute(1, 2, 0), output['s_v_r'])
                    loss_sa_sla = self.MSE(output['s_a'].permute(1, 2, 0), output['s_a_r'])
                    loss_s_sr = loss_sl_slr + loss_sv_slv + loss_sa_sla

                    # ========== 解耦+对齐损失 (v3: 重平衡) ==========
                    vicreg_loss = output.get('vicreg_loss', 0)
                    ot_loss = output.get('ot_loss', 0)

                    vicreg_val = vicreg_weight * vicreg_loss if isinstance(vicreg_loss, torch.Tensor) else 0
                    ot_val = ot_weight * ot_loss if isinstance(ot_loss, torch.Tensor) else 0

                    # v3: 熵正则化 - 鼓励gate差异化(减少熵 = 更尖峰分布 = 更有差异化)
                    gate_entropy = output.get('gate_entropy', None)
                    gate_entropy_val = 0
                    if gate_entropy is not None:
                        # 最大化熵 = 均匀分布(不好), 最小化熵 = 过度集中(也不好)
                        # 我们想要中等熵, 所以用二次惩罚: 让熵趋近target
                        max_entropy = math.log(4)  # 4个模态的最大熵
                        target_entropy = max_entropy * 0.6  # 目标: 中等差异化
                        gate_entropy_val = gate_entropy_weight * (gate_entropy - target_entropy) ** 2

                    # v3: 重平衡损失 = task + recon*0.3 + s_sr*0.1 + vicreg*0.05 + ot*0.05 + entropy_reg
                    combined_loss = (loss_task
                                     + recon_weight * loss_recon
                                     + s_sr_weight * loss_s_sr
                                     + vicreg_val
                                     + ot_val
                                     + gate_entropy_val)

                    # 监控辅助损失
                    if isinstance(vicreg_loss, torch.Tensor):
                        vicreg_loss_sum += vicreg_loss.item()
                        vicreg_loss_count += 1
                    if isinstance(ot_loss, torch.Tensor):
                        ot_loss_sum += ot_loss.item()
                        ot_loss_count += 1

                    # v2: 监控VICReg分量
                    vicreg_comp = output.get('vicreg_components', {})
                    if vicreg_comp:
                        var_s_sum += vicreg_comp.get('var_s', 0).item() if isinstance(vicreg_comp.get('var_s', 0), torch.Tensor) else 0
                        var_c_sum += vicreg_comp.get('var_c', 0).item() if isinstance(vicreg_comp.get('var_c', 0), torch.Tensor) else 0
                        cov_s_sum += vicreg_comp.get('cov_s', 0).item() if isinstance(vicreg_comp.get('cov_s', 0), torch.Tensor) else 0
                        cov_c_sum += vicreg_comp.get('cov_c', 0).item() if isinstance(vicreg_comp.get('cov_c', 0), torch.Tensor) else 0
                        cov_sc_sum += vicreg_comp.get('cov_sc', 0).item() if isinstance(vicreg_comp.get('cov_sc', 0), torch.Tensor) else 0
                        inv_cc_sum += vicreg_comp.get('inv_cc', 0).item() if isinstance(vicreg_comp.get('inv_cc', 0), torch.Tensor) else 0

                    # v2: 监控gate值
                    gates = output.get('gates', None)
                    if gates is not None:
                        gate_l_sum += gates[:, 0].mean().item()
                        gate_v_sum += gates[:, 1].mean().item()
                        gate_a_sum += gates[:, 2].mean().item()
                        gate_c_sum += gates[:, 3].mean().item()
                        gate_count += 1

                    # 损失分量监控
                    loss_task_sum += loss_task.item()
                    loss_recon_sum += loss_recon.item()
                    loss_s_sr_sum += loss_s_sr.item()

                    combined_loss.backward()

                    # 梯度裁剪: clip_grad_norm_
                    if self.args.grad_clip != -1.0:
                        params = list(model[0].parameters())
                        nn.utils.clip_grad_norm_(params, self.args.grad_clip)

                    train_loss += combined_loss.item()

                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())
                    if not left_epochs:
                        optimizer.step()
                        # v3: 每个optimizer step后更新EMA编码器
                        self._update_ema_encoders(model[0])
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    optimizer.step()
                    self._update_ema_encoders(model[0])

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)

            vicreg_loss_avg = vicreg_loss_sum / vicreg_loss_count if vicreg_loss_count > 0 else 0.0
            ot_loss_avg = ot_loss_sum / ot_loss_count if ot_loss_count > 0 else 0.0

            # v2: 详细日志
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN -({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"task: {round(loss_task_sum / len(dataloader['train']), 4)} "
                f"recon: {round(loss_recon_sum / len(dataloader['train']), 4)} "
                f"s_sr: {round(loss_s_sr_sum / len(dataloader['train']), 4)} "
                f"vicreg: {round(vicreg_loss_avg, 4)} "
                f"ot: {round(ot_loss_avg, 4)} "
                f"{dict_to_str(train_results)}"
            )

            # v2: VICReg分量日志
            if vicreg_loss_count > 0:
                logger.info(
                    f"   VICReg分量 - var_s: {round(var_s_sum / vicreg_loss_count, 4)} "
                    f"var_c: {round(var_c_sum / vicreg_loss_count, 4)} "
                    f"cov_s: {round(cov_s_sum / vicreg_loss_count, 4)} "
                    f"cov_c: {round(cov_c_sum / vicreg_loss_count, 4)} "
                    f"cov_sc: {round(cov_sc_sum / vicreg_loss_count, 4)} "
                    f"inv_cc: {round(inv_cc_sum / vicreg_loss_count, 4)}"
                )

            # v2: Gate值日志
            if gate_count > 0:
                # v3: 获取gate温度值
                temperature_val = 1.0
                if hasattr(model[0], 'quality_gate_fusion') and hasattr(model[0].quality_gate_fusion, 'log_temperature'):
                    temperature_val = model[0].quality_gate_fusion.log_temperature.exp().item()
                logger.info(
                    f"   Gate权重 - l: {round(gate_l_sum / gate_count, 4)} "
                    f"v: {round(gate_v_sum / gate_count, 4)} "
                    f"a: {round(gate_a_sum / gate_count, 4)} "
                    f"c: {round(gate_c_sum / gate_count, 4)} "
                    f"temp: {round(temperature_val, 4)}"
                )

            # validation
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step()
            # save each epoch model
            torch.save(model[0].state_dict(), './pt/' + str(self.args.dataset_name) + '_' + str(epochs) + '.pth')
            # save best model
            isBetter = cur_valid <= (best_valid - min_delta) if min_or_max == 'min' else cur_valid >= (best_valid + min_delta)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                model_save_path = './pt/DLF' + str(self.args.dataset_name)+'.pth'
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
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results
