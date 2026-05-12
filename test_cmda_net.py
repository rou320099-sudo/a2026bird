"""
CMDA-Net 端到端Shape验证脚本
验证所有输出key的维度正确性
"""
import sys
sys.path.insert(0, '.')
import torch
from easydict import EasyDict

# 构造模拟args
args = EasyDict({
    'model_name': 'DLF',
    'dataset_name': 'mosi',
    'need_data_aligned': True,
    'use_bert': False,
    'feature_dims': [768, 5, 20],
    'dst_feature_dim_nheads': [50, 10],
    'nlevels': 1,
    'attn_dropout': 0.3,
    'attn_dropout_a': 0.2,
    'attn_dropout_v': 0.2,
    'relu_dropout': 0.0,
    'embed_dropout': 0.2,
    'res_dropout': 0.0,
    'output_dropout': 0.5,
    'text_dropout': 0.3,
    'attn_mask': True,
    'conv1d_kernel_size_l': 5,
    'conv1d_kernel_size_a': 5,
    'conv1d_kernel_size_v': 5,
    # CMDA-Net参数
    'vicreg_lambda_var': 1.0,
    'vicreg_lambda_cov': 0.1,
    'vicreg_lambda_inv': 1.0,
    'c_encoder_layers': 2,
    'num_refine_layers': 2,
    'refine_heads': 5,
    'refine_dropout': 0.1,
    'ot_epsilon': 1.0,
    'ot_niter': 3,
    'gate_net_dim': 32,
})

# 构建模型
from trains.singleTask.model.DLF import DLF
model = DLF(args)
model.eval()

# 模拟输入 (MOSI aligned)
B = 16
text = torch.randn(B, 50, 768)
audio = torch.randn(B, 50, 5)
video = torch.randn(B, 50, 20)

print("=" * 60)
print("CMDA-Net 端到端Shape验证")
print("=" * 60)

with torch.no_grad():
    output = model(text, audio, video)

# 验证所有输出key
expected = {
    'output_logit': [B, 1],
    'logits_l_hetero': [B, 1],
    'logits_v_hetero': [B, 1],
    'logits_a_hetero': [B, 1],
    'logits_c': [B, 1],
    's_l': [46, B, 50],   # [seq, batch, dim] after refinement
    's_v': [46, B, 50],
    's_a': [46, B, 50],
    'c_l': [46, B, 50],
    'c_v': [46, B, 50],
    'c_a': [46, B, 50],
    's_l_r': [B, 50, 46],  # [batch, dim, seq]
    's_v_r': [B, 50, 46],
    's_a_r': [B, 50, 46],
    'recon_l': [46, B, 50],  # [seq, batch, dim]
    'recon_v': [46, B, 50],
    'recon_a': [46, B, 50],
    'origin_l': [46, B, 50],
    'origin_v': [46, B, 50],
    'origin_a': [46, B, 50],
    'c_l_sim': [B, 50],
    'c_v_sim': [B, 50],
    'c_a_sim': [B, 50],
}

all_pass = True
for key, expected_shape in expected.items():
    val = output[key]
    actual_shape = list(val.shape)
    status = "OK" if actual_shape == expected_shape else "FAIL"
    if actual_shape != expected_shape:
        all_pass = False
    print(f"  {status} {key}: expected {expected_shape}, got {actual_shape}")

# 验证辅助loss
print(f"\n  vicreg_loss: {output['vicreg_loss'].item():.4f}")
print(f"  ot_loss: {output['ot_loss'].item():.4f}")
print(f"  gates: {output['gates'].shape}")

# 总数
print(f"\n  输出字典key总数: {len(output)}")
print(f"  期望key总数: {len(expected) + 3}")  # +3 for vicreg/ot/gates

# 参数量统计
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  总参数量: {total_params:,}")
print(f"  可训练参数量: {trainable_params:,}")

if all_pass:
    print("\n[OK] 所有Shape验证通过！CMDA-Net可运行。")
else:
    print("\n[FAIL] 有Shape不匹配，需检查数据流。")
