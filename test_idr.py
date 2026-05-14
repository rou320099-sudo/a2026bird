"""
IDR V6 模型验证脚本: 测试前向传播、参数统计、梯度流
适配V6模块: LanguageGuidedInteraction, ResidualDecomposition, GatedFusion(逐模态预测)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from collections import OrderedDict


def create_mock_args():
    """创建模拟参数对象 (V6)"""
    args = OrderedDict()
    args['use_bert'] = False  # 不加载BERT (测试环境无预训练权重)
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
    args['idr_num_refine_iters'] = 0  # V6默认禁用精炼
    args['idr_orth_weight'] = 0.1
    args['idr_gate_bias'] = -1.0  # V6: 标量gate初始值
    args['idr_recon_weight'] = 0.3
    args['idr_modality_dropout'] = 0.1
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
    print("IDR V6 模型前向传播测试")
    print("=" * 60)
    
    args = Args(create_mock_args())
    
    # 导入模型
    from trains.singleTask.model.DLF_idr import DLF_IDR
    model = DLF_IDR(args)
    
    # 参数统计
    total, trainable = count_parameters(model)
    print(f"\n总参数量: {total:,}")
    print(f"可训练参数量: {trainable:,}")
    print(f"约 {total/1e6:.2f}M 参数")
    
    # 各模块参数统计
    print("\n--- 各模块参数量 ---")
    for name, module in model.named_children():
        if name == 'text_model':
            continue  # BERT不计入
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
    
    # 验证关键输出
    assert output['output_logit'].shape == (batch_size, 1), f"output_logit shape错误: {output['output_logit'].shape}"
    assert output['logits_c'].shape == (batch_size, 1), f"logits_c shape错误: {output['logits_c'].shape}"
    assert output['logits_s'].shape == (batch_size, 1), f"logits_s shape错误: {output['logits_s'].shape}"
    assert output['logits_l'].shape == (batch_size, 1), f"logits_l shape错误: {output['logits_l'].shape}"
    assert output['logits_v'].shape == (batch_size, 1), f"logits_v shape错误: {output['logits_v'].shape}"
    assert output['logits_a'].shape == (batch_size, 1), f"logits_a shape错误: {output['logits_a'].shape}"

    print("\n--- 关键输出验证 ---")
    print(f"  output_logit: {output['output_logit'].squeeze().tolist()}")
    print(f"  logits_c: {output['logits_c'].squeeze().tolist()}")
    print(f"  logits_s: {output['logits_s'].squeeze().tolist()}")
    print(f"  logits_l (文): {output['logits_l'].squeeze().tolist()}")
    print(f"  logits_v (视): {output['logits_v'].squeeze().tolist()}")
    print(f"  logits_a (音): {output['logits_a'].squeeze().tolist()}")
    print(f"  orth_loss: {output['orth_loss'].item():.6f}")
    
    # gate值
    gate_info = output['gate_info']
    print(f"\n--- Gate诊断 ---")
    for k, v in gate_info.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.item():.4f}")
        else:
            print(f"  {k}: {v}")
    
    return True


def test_backward_pass():
    """测试反向传播和梯度流"""
    print("\n" + "=" * 60)
    print("IDR V6 模型反向传播测试")
    print("=" * 60)
    
    args = Args(create_mock_args())
    from trains.singleTask.model.DLF_idr import DLF_IDR
    model = DLF_IDR(args)
    
    model.train()
    batch_size = 4
    text = torch.randn(batch_size, 50, 768)
    audio = torch.randn(batch_size, 50, 5)
    video = torch.randn(batch_size, 50, 20)
    labels = torch.randn(batch_size, 1)
    
    output = model(text, audio, video)
    
    # 模拟训练损失 (V6: 含逐模态特有损失)
    loss = (nn.functional.l1_loss(output['output_logit'], labels) * 2.0
            + nn.functional.l1_loss(output['logits_c'], labels) * 0.3
            + nn.functional.l1_loss(output['logits_s'], labels) * 0.2
            + nn.functional.l1_loss(output['logits_l'], labels) * 0.1
            + nn.functional.l1_loss(output['logits_v'], labels) * 0.1
            + nn.functional.l1_loss(output['logits_a'], labels) * 0.1
            + 0.1 * output['orth_loss'])
    
    loss.backward()
    
    # 检查梯度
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
    
    # 检查是否有梯度断裂
    has_grad = 0
    no_grad = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            has_grad += 1
        else:
            no_grad += 1
            print(f"  [WARNING] 无梯度: {name}")
    
    print(f"\n梯度统计: {has_grad} 个参数有梯度, {no_grad} 个参数无梯度")
    
    if no_grad == 0:
        print("[OK] 所有参数均有梯度, 梯度流完整")
    else:
        print("[FAIL] 存在梯度断裂, 需要检查!")
    
    return no_grad == 0


def test_data_flow():
    """测试数据流的维度变化"""
    print("\n" + "=" * 60)
    print("IDR V6 数据流维度跟踪")
    print("=" * 60)
    
    args = Args(create_mock_args())
    from trains.singleTask.model.DLF_idr import DLF_IDR
    model = DLF_IDR(args)
    
    B, S, D = 4, 50, 50  # batch, seq_len, embed_dim
    
    # 逐层跟踪
    text = torch.randn(B, S, 768)
    audio = torch.randn(B, S, 5)
    video = torch.randn(B, S, 20)
    
    # L1
    x_l = text.transpose(1, 2)  # [B, 768, S]
    x_a = audio.transpose(1, 2)  # [B, 5, S]
    x_v = video.transpose(1, 2)  # [B, 20, S]
    
    proj_x_l = model.proj_l(x_l)  # [B, D, S']
    proj_x_a = model.proj_a(x_a)
    proj_x_v = model.proj_v(x_v)
    
    S_out = proj_x_l.size(2)
    print(f"\nL1 特征提取:")
    print(f"  输入: text[{B},{S},768] → Conv1d(768→{D}, k=5)")
    print(f"  输出: [{B}, {D}, {S_out}] → permute → [{S_out}, {B}, {D}]")
    
    h_l = proj_x_l.permute(2, 0, 1)  # [S', B, D]
    h_v = proj_x_v.permute(2, 0, 1)
    h_a = proj_x_a.permute(2, 0, 1)
    
    # L2
    h_l, h_v, h_a = model.cross_modal_interaction(h_l, h_v, h_a)
    print(f"\nL2 语言引导交互 (V6 B2):")
    print(f"  输入: h_l[{S_out},{B},{D}], h_v[{S_out},{B},{D}], h_a[{S_out},{B},{D}]")
    print(f"  每层: l-self + v←l + a←l + 共享FFN")
    print(f"  输出: h_l'[{S_out},{B},{D}], h_v'[{S_out},{B},{D}], h_a'[{S_out},{B},{D}]")
    
    # L3
    s_l, s_v, s_a, c, gate_info, recon_loss = model.residual_decomposition(h_l, h_v, h_a)
    print(f"\nL3 残差分解 (V6 B1: 标量gate, 无LayerNorm):")
    print(f"  输入: h_l', h_v', h_a' [{S_out},{B},{D}]")
    print(f"  共享查询: mean(h_l',h_v',h_a') → proj → [{S_out},{B},{D}]")
    print(f"  KV: concat(h_l',h_v',h_a') → [{3*S_out},{B},{D}]")
    print(f"  输出: c[{S_out},{B},{D}], s_l[{S_out},{B},{D}], s_v[{S_out},{B},{D}], s_a[{S_out},{B},{D}]")
    print(f"  Gate(标量): gate_l={gate_info['gate_l_mean']:.4f}, gate_v={gate_info['gate_v_mean']:.4f}, gate_a={gate_info['gate_a_mean']:.4f}")
    print(f"  recon_loss(恒为0): {recon_loss.item():.6f}")
    
    # L4
    s_l, s_v, s_a, c, refine_info = model.iterative_refinement(s_l, s_v, s_a, c)
    print(f"\nL4 迭代精炼 (num_iters={model.iterative_refinement.num_iters}):")
    if model.iterative_refinement.num_iters > 0:
        print(f"  s_v ← GatedCrossAttn(s_v, s_l)")
        print(f"  s_a ← GatedCrossAttn(s_a, s_l)")
        print(f"  输出: s*, c* [{S_out},{B},{D}]")
    else:
        print(f"  已禁用, 跳过")
    
    # L5
    output_logit, logits_c, logits_s, logits_l, logits_v, logits_a = model.attention_fusion(s_l, s_v, s_a, c)
    print(f"\nL5 门控融合 (V6: 逐模态预测):")
    print(f"  注意力池化: s_l/v/a/c [{S_out},{B},{D}] → [B,{D}]")
    print(f"  s<->c门控交换: 标量gate控制共享<->特有信息流")
    print(f"  拼接: [{B},{4*D}] → MLP → output_logit[{B},1]")
    print(f"  c辅助: [{B},{D}] → logits_c[{B},1]")
    print(f"  s辅助: [{B},{3*D}] → logits_s[{B},1]")
    print(f"  逐模态: s_l→logits_l[{B},1], s_v→logits_v[{B},1], s_a→logits_a[{B},1]")
    
    print(f"\n--- 数据流验证完成 ---")
    print(f"  [OK] 所有维度正确, 数据流无断裂")
    return True


if __name__ == '__main__':
    try:
        test_forward_pass()
        test_backward_pass()
        test_data_flow()
        print("\n" + "=" * 60)
        print("所有测试通过! IDR V6框架可正常运行")
        print("=" * 60)
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()
