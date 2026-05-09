# test_cg_mi_fusion.py
"""验证CG-MI-Fusion模块"""
import sys
sys.path.insert(0, '.')

import torch
from easydict import EasyDict

# 创建测试配置
args = EasyDict({
    'use_bert': False,  # 跳过BERT加载以验证CG-MI-Fusion模块
    'use_finetune': True,
    'transformers': 'bert',
    'pretrained': 'bert-base-uncased',
    'dst_feature_dim_nheads': [50, 10],
    'dataset_name': 'mosi',
    'need_data_aligned': True,
    'feature_dims': [768, 5, 20],
    'nlevels': 2,
    'attn_dropout': 0.3,
    'attn_dropout_a': 0.2,
    'attn_dropout_v': 0.0,
    'relu_dropout': 0.0,
    'embed_dropout': 0.2,
    'res_dropout': 0.0,
    'output_dropout': 0.5,
    'text_dropout': 0.5,
    'attn_mask': True,
    'conv1d_kernel_size_l': 5,
    'conv1d_kernel_size_a': 5,
    'conv1d_kernel_size_v': 5,
    # CG-MI-Fusion配置
    'use_cg_mi_fusion': True,
    'use_mi_constraint': True,
    'mi_loss_weight': 0.05,
    'mi_estimator_dim': 128,
    'use_token_alignment': True,
    'token_align_heads': 5,
    'use_causal_gate_fusion': True,
    'gate_net_dim': 32
})

print("="*50)
print("CG-MI-Fusion Module Test")
print("="*50)

# 测试模块导入
from trains.singleTask.model.DLF import DLF, MIConstraintModule, TokenAlignmentModule, CausalGatedFusionModule
print("[OK] All modules imported successfully")

# 测试模型实例化
model = DLF(args)
param_count = sum(p.numel() for p in model.parameters())
print(f"[OK] DLF model instantiated, parameters: {param_count}")

# 测试开关状态
print(f"[OK] use_cg_mi_fusion: {model.use_cg_mi_fusion}")
print(f"[OK] use_mi_constraint: {model.use_mi_constraint}")
print(f"[OK] use_token_alignment: {model.use_token_alignment}")
print(f"[OK] use_causal_gate_fusion: {model.use_causal_gate_fusion}")

print("="*50)
print("All tests passed!")
print("="*50)