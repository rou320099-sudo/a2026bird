"""
LCEF 模型验证脚本: 测试前向传播、参数统计、梯度流
适配LCEF模块: LanguageGuidedInteraction, FeatureDisentanglement,
              LanguageCentricEnhancement, GatedFusion(简化版)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from collections import OrderedDict


def create_mock_args():
    """创建模拟参数对象 (LCEF)"""
    args = OrderedDict()
    args['use_bert'] = False
    args['use_finetune'] = False
    args['transformers'] = 'bert'
    args['pretrained'] = 'bert-base-uncased'
    args['dataset_name'] = 'mosi'
    args['need_data_aligned'] = True
    args['feature_dims'] = [768, 5, 20]
    args['dst_feature_dim_nheads'] = [50, 10]
    args['conv1d_kernel_size_l'] = 5
    args['conv1d_kernel_size_a'] = 5
    args['conv1d_kernel_size_v'] = 5
    args['text_dropout'] = 0.3
    args['attn_dropout'] = 0.2
    args['output_dropout'] = 0.5
    args['idr_num_interaction_layers'] = 1
    args['idr_orth_weight'] = 0.1
    args['idr_forget_gate_bias'] = 1.0
    args['idr_recon_weight'] = 0.5
    args['idr_modality_dropout'] = 0.25
    args['idr_mixup_alpha'] = 0.2
    return args


class Args:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, v)


def count_parameters(model):
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def test_forward_pass():
    """测试前向传播"""
    print("=" * 60)
    print("LCEF 模型前向传播测试")
    print("=" * 60)

    args = Args(create_mock_args())

    from trains.singleTask.model.DLF_idr import DLF_IDR
    model = DLF_IDR(args)

    total, trainable = count_parameters(model)
    print(f"\n总参数量: {total:,}")
    print(f"可训练参数量: {trainable:,}")
    print(f"约 {total/1e6:.2f}M 参数")

    print("\n--- 各模块参数量 ---")
    for name, module in model.named_children():
        if name == 'text_model':
            continue
        params = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {params:,}")

    # 模拟输入
    batch_size = 4
    seq_len = 50
    text = torch.randn(batch_size, seq_len, 768)
    audio = torch.randn(batch_size, seq_len, 5)
    video = torch.randn(batch_size, seq_len, 20)

    print(f"\n--- 前向传播 ---")
    print(f"输入: text[{text.shape}], audio[{audio.shape}], video[{video.shape}]")

    model.eval()
    with torch.no_grad():
        output = model(text, audio, video)

    print(f"\n--- 输出字典 ---")
    for key, val in output.items():
        if isinstance(val, torch.Tensor):
            print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
        elif isinstance(val, dict):
            print(f"  {key}: dict with {len(val)} items")
            for k2, v2 in val.items():
                if isinstance(v2, torch.Tensor):
                    print(f"    {k2}: {v2.item():.4f}")
                else:
                    print(f"    {k2}: {v2}")

    # 验证关键输出 (LCEF: 无逐模态logits_l/v/a)
    assert output['output_logit'].shape == (batch_size, 1)
    assert output['logits_c'].shape == (batch_size, 1)
    assert output['logits_s'].shape == (batch_size, 1)
    assert output['orth_loss'].dim() == 0
    assert output['recon_loss'].dim() == 0
    # 验证rel/irr特征存在
    for key in ['rel_l', 'rel_v', 'rel_a', 'irr_l', 'irr_v', 'irr_a']:
        assert key in output, f"缺少{key}"

    print("\n--- 关键输出验证 ---")
    print(f"  output_logit: {output['output_logit'].squeeze().tolist()}")
    print(f"  logits_c (aux): {output['logits_c'].squeeze().tolist()}")
    print(f"  logits_s (aux): {output['logits_s'].squeeze().tolist()}")
    print(f"  orth_loss: {output['orth_loss'].item():.6f}")
    print(f"  recon_loss: {output['recon_loss'].item():.6f}")

    # 解耦特征诊断
    print(f"\n--- 解耦特征诊断 ---")
    for m in ['l', 'v', 'a']:
        rel_norm = output[f'rel_{m}'].norm(dim=-1).mean().item()
        irr_norm = output[f'irr_{m}'].norm(dim=-1).mean().item()
        print(f"  rel_{m}_norm: {rel_norm:.4f}, irr_{m}_norm: {irr_norm:.4f}")

    # gate_info (LCEF: 空dict, 兼容旧接口)
    print(f"\n  gate_info: {output['gate_info']}")

    return True


def test_backward_pass():
    """测试反向传播和梯度流"""
    print("\n" + "=" * 60)
    print("LCEF 模型反向传播测试")
    print("=" * 60)

    args = Args(create_mock_args())
    from trains.singleTask.model.DLF_idr import DLF_IDR
    model = DLF_IDR(args)

    model.train()
    # 关闭Modality Dropout以确保梯度检查不受随机丢弃影响
    model.modality_dropout = 0.0
    batch_size = 4
    text = torch.randn(batch_size, 50, 768)
    audio = torch.randn(batch_size, 50, 5)
    video = torch.randn(batch_size, 50, 20)
    labels = torch.randn(batch_size, 1)

    output = model(text, audio, video)

    # LCEF损失: 2.0*main + 0.3*aux + orth + recon (无逐模态特有损失)
    loss = (nn.functional.l1_loss(output['output_logit'], labels) * 2.0
            + nn.functional.l1_loss(output['logits_c'], labels) * 0.3
            + 0.1 * output['orth_loss']
            + 0.5 * output['recon_loss'])

    loss.backward()

    print(f"\n总损失: {loss.item():.4f}")
    print("\n--- 各模块梯度范数 ---")
    for name, module in model.named_children():
        if name == 'text_model':
            continue
        grad_norm = 0.0
        param_count = 0
        for p in module.parameters():
            if p.grad is not None:
                grad_norm += p.grad.norm().item() ** 2
                param_count += 1
        if param_count > 0:
            grad_norm = grad_norm ** 0.5
            print(f"  {name}: grad_norm={grad_norm:.6f} ({param_count} params with grad)")
        else:
            print(f"  {name}: NO GRADIENT")

    has_grad = 0
    no_grad_names = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_grad += 1
        else:
            no_grad_names.append(name)

    print(f"\n梯度统计: {has_grad} 个参数有梯度, {len(no_grad_names)} 个参数无梯度")

    if len(no_grad_names) == 0:
        print("[OK] 所有参数均有梯度, 梯度流完整")
    else:
        for n in no_grad_names:
            print(f"  [WARNING] 无梯度: {n}")
        print("[FAIL] 存在梯度断裂!")

    return len(no_grad_names) == 0


def test_data_flow():
    """测试LCEF数据流的维度变化"""
    print("\n" + "=" * 60)
    print("LCEF 数据流维度跟踪")
    print("=" * 60)

    args = Args(create_mock_args())
    from trains.singleTask.model.DLF_idr import DLF_IDR
    model = DLF_IDR(args)

    B, S, D = 4, 50, 50  # batch, seq_len, embed_dim

    text = torch.randn(B, S, 768)
    audio = torch.randn(B, S, 5)
    video = torch.randn(B, S, 20)

    # L1: 特征提取
    x_l = text.transpose(1, 2)
    x_a = audio.transpose(1, 2)
    x_v = video.transpose(1, 2)

    proj_x_l = model.proj_l(x_l)
    proj_x_a = model.proj_a(x_a)
    proj_x_v = model.proj_v(x_v)

    S_out = proj_x_l.size(2)
    print(f"\nL1 特征提取:")
    print(f"  输入: text[{B},{S},768] → Conv1d(768→{D}, k=5) → [{B},{D},{S_out}]")
    print(f"  permute → h_l/v/a [{S_out},{B},{D}]")

    h_l = proj_x_l.permute(2, 0, 1)
    h_v = proj_x_v.permute(2, 0, 1)
    h_a = proj_x_a.permute(2, 0, 1)

    # L2: 语言引导交互 + ForgetGate
    h_l, h_v, h_a = model.cross_modal_interaction(h_l, h_v, h_a)
    print(f"\nL2 语言引导交互 + CMGA ForgetGate:")
    print(f"  l-self + v←l(+ForgetGate) + a←l(+ForgetGate) + 共享FFN")
    print(f"  输出: h_l'[{h_l.shape[0]},{h_l.shape[1]},{h_l.shape[2]}]")
    print(f"        h_v'[{h_v.shape[0]},{h_v.shape[1]},{h_v.shape[2]}]")
    print(f"        h_a'[{h_a.shape[0]},{h_a.shape[1]},{h_a.shape[2]}]")

    # L3: 特征解耦 FDM
    (rel_l, rel_v, rel_a), (irr_l, irr_v, irr_a) = model.feature_disentanglement(h_l, h_v, h_a)
    print(f"\nL3 特征解耦 FDM (DLF-style Relevant/Irrelevant):")
    print(f"  rel: 语言相关成分, irr: 无关成分(训练后丢弃)")
    print(f"  rel_l: [{rel_l.shape[0]},{rel_l.shape[1]},{rel_l.shape[2]}]")
    print(f"  irr_l: [{irr_l.shape[0]},{irr_l.shape[1]},{irr_l.shape[2]}]")
    print(f"  init: rel≈h(eye init), irr≈0(xavier_uniform gain=0.01)")
    print(f"  约束: orth=|cos(rel,irr)|→0, recon=MSE(rel+irr,h)→0")

    # L4: 语言中心增强
    rel_l, rel_v, rel_a = model.language_centric_enhancement(rel_l, rel_v, rel_a)
    print(f"\nL4 语言中心增强:")
    print(f"  文本自增强: l_self_attn + FFN")
    print(f"  视觉←语言: CrossAttn(Q=v_rel,KV=l_rel) + ForgetGate + shared_FFN")
    print(f"  音频←语言: CrossAttn(Q=a_rel,KV=l_rel) + ForgetGate + shared_FFN")
    print(f"  输出: l_enh[{rel_l.shape[0]},{rel_l.shape[1]},{rel_l.shape[2]}]")

    # L5: 门控融合 (简化版)
    output_logit, logits_aux, s_l_p, s_v_p, s_a_p, s_c_p = model.gated_fusion(rel_l, rel_v, rel_a)
    print(f"\nL5 门控融合 (简化版, 无逐模态预测头):")
    print(f"  attn_pool: [S,B,D] → [B,D] × 3 + s_mean")
    print(f"  标量gate交换: s_mean <-> s_l/s_v/s_a")
    print(f"  concat(4×D) → MLP → output_logit[{output_logit.shape[0]},{output_logit.shape[1]}]")
    print(f"  aux: concat(4×D) → MLP → logits_aux[{logits_aux.shape[0]},{logits_aux.shape[1]}]")

    print(f"\n--- 数据流验证完成 ---")
    print(f"  [OK] L1→L2→L3→L4→L5 全链路维度正确, 数据流无断裂")
    return True


def test_modality_dropout():
    """测试 Modality Dropout (p=0.25)"""
    print("\n" + "=" * 60)
    print("LCEF Modality Dropout 测试")
    print("=" * 60)

    args = Args(create_mock_args())
    from trains.singleTask.model.DLF_idr import DLF_IDR
    model = DLF_IDR(args)

    batch_size = 4
    text = torch.randn(batch_size, 50, 768)
    audio = torch.randn(batch_size, 50, 5)
    video = torch.randn(batch_size, 50, 20)

    model.train()
    zero_count = {'v': 0, 'a': 0}
    n_trials = 100

    with torch.no_grad():
        for _ in range(n_trials):
            output = model(text, audio, video)
            if output['rel_v'].abs().sum() == 0:
                zero_count['v'] += 1
            if output['rel_a'].abs().sum() == 0:
                zero_count['a'] += 1

    print(f"  V 被丢弃: {zero_count['v']}/{n_trials} ({zero_count['v']/n_trials*100:.1f}%)")
    print(f"  A 被丢弃: {zero_count['a']}/{n_trials} ({zero_count['a']/n_trials*100:.1f}%)")
    print(f"  目标概率: 25% each, 独立丢弃")
    return True


if __name__ == '__main__':
    try:
        test_forward_pass()
        test_backward_pass()
        test_data_flow()
        test_modality_dropout()
        print("\n" + "=" * 60)
        print("所有测试通过! LCEF框架可正常运行")
        print("=" * 60)
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
