"""v3修改验证脚本 - 一次性验证所有改动"""
import sys, torch, argparse
sys.path.insert(0, '.')

from trains.singleTask.model.DLF import DLF
from trains.singleTask.DLF import MSE, DLF as Trainer

args = argparse.Namespace(
    dataset_name='mosi', need_data_aligned=True, use_bert=True, use_finetune=True,
    transformers='bert', pretrained='bert-base-uncased',
    feature_dims=[768, 5, 20], dst_feature_dim_nheads=[50, 10],
    nlevels=1, attn_dropout=0.3, attn_dropout_a=0.2, attn_dropout_v=0.2,
    relu_dropout=0.0, embed_dropout=0.2, res_dropout=0.0, output_dropout=0.3,
    text_dropout=0.3, attn_mask=True,
    conv1d_kernel_size_l=5, conv1d_kernel_size_a=5, conv1d_kernel_size_v=5,
    c_encoder_layers=1, vicreg_lambda_var=25.0, vicreg_lambda_cov=1.0, vicreg_lambda_inv=1.0,
    ot_epsilon=0.1, ot_niter=5, gate_net_dim=32
)

model = DLF(args)
model.eval()

# 构造输入: [B, 3, S] - input_ids, mask, segment_ids
text = torch.zeros(4, 3, 50, dtype=torch.long)
text[:, 0, :] = torch.randint(0, 30522, (4, 50))
text[:, 1, :] = 1
audio = torch.randn(4, 50, 5)
video = torch.randn(4, 50, 20)

print("=== 1. Forward Pass ===")
with torch.no_grad():
    out = model(text, audio, video)

for k, v in out.items():
    if isinstance(v, torch.Tensor):
        print(f'  {k}: {v.shape}')
    elif isinstance(v, dict):
        for kk, vv in v.items():
            if isinstance(vv, torch.Tensor):
                print(f'  {k}.{kk}: {vv.shape}')

print("\n=== 2. Loss Computation ===")
mse = MSE()
loss_recon = mse(out['recon_l'], out['origin_l'])
loss_s_sr = mse(out['s_l'].permute(1,2,0), out['s_l_r'])
vl = out['vicreg_loss'].item()
ol = out['ot_loss'].item()
ge = out['gate_entropy'].item()
gt = out['gates']
print(f'  recon_loss: {loss_recon.item():.4f}')
print(f'  s_sr_loss: {loss_s_sr.item():.4f}')
print(f'  vicreg_loss: {vl:.4f}')
print(f'  ot_loss: {ol:.4f}')
print(f'  gate_entropy: {ge:.4f}')
print(f'  gates: {gt}')

print("\n=== 3. Backward Pass ===")
model.train()
out2 = model(text, audio, video)
loss = out2['vicreg_loss'] + out2['ot_loss'] + out2['gate_entropy'] + loss_recon
loss.backward()
print('  Backward OK')

print("\n=== 4. EMA Encoders ===")
trainer = Trainer(args)
trainer._init_ema_encoders(model)
has_ema = hasattr(model, 'ema_encoder_s_l')
print(f'  EMA encoders created: {has_ema}')
if has_ema:
    trainer._update_ema_encoders(model)
    print('  EMA update OK')

print("\n=== 5. Forward with EMA ===")
model.eval()
with torch.no_grad():
    out3 = model(text, audio, video)
print(f'  output_logit: {out3["output_logit"].shape}')

# v3: 验证gate温度参数
temp_val = model.quality_gate_fusion.log_temperature.exp().item()
print(f'  gate_temperature: {temp_val:.4f}')

# 参数量统计
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'\n=== 6. Parameter Count ===')
print(f'  Total: {total_params:,}')
print(f'  Trainable: {trainable_params:,}')

print('\n*** ALL CHECKS PASSED ***')
