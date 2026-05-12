"""Quick test for CMDA-Net v2 model"""
import sys
sys.path.insert(0, '.')
import torch
from trains.singleTask.model.DLF import DLF
from trains.singleTask.DLF import MSE
import argparse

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

with torch.no_grad():
    # BertTextEncoder expects [B, 3, S]: input_ids, mask, segment_ids
    text = torch.randint(0, 30522, (4, 3, 50))  # BERT vocab size
    audio = torch.randn(4, 50, 5)
    video = torch.randn(4, 50, 20)
    output = model(text, audio, video)
    
    print("=== Output shapes ===")
    for k, v in output.items():
        if isinstance(v, torch.Tensor):
            print(f'  {k}: {v.shape}')
        elif isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, torch.Tensor):
                    print(f'  {k}.{kk}: {vv.shape}')
                else:
                    print(f'  {k}.{kk}: {vv}')
        else:
            print(f'  {k}: {type(v)}')
    
    # Test loss computation
    mse = MSE()
    
    # recon loss
    loss_recon_l = mse(output['recon_l'], output['origin_l'])
    loss_recon_v = mse(output['recon_v'], output['origin_v'])
    loss_recon_a = mse(output['recon_a'], output['origin_a'])
    print(f'\nrecon_loss: l={loss_recon_l.item():.4f} v={loss_recon_v.item():.4f} a={loss_recon_a.item():.4f}')
    
    # s_sr loss
    loss_s_l = mse(output['s_l'].permute(1, 2, 0), output['s_l_r'])
    loss_s_v = mse(output['s_v'].permute(1, 2, 0), output['s_v_r'])
    loss_s_a = mse(output['s_a'].permute(1, 2, 0), output['s_a_r'])
    print(f's_sr_loss: l={loss_s_l.item():.4f} v={loss_s_v.item():.4f} a={loss_s_a.item():.4f}')
    
    # vicreg & ot
    vl = output['vicreg_loss']
    ol = output['ot_loss']
    print(f'vicreg_loss: {vl.item():.4f}')
    print(f'ot_loss: {ol.item():.4f}')
    print(f'gates: {output["gates"]}')
    print(f'output_logit: {output["output_logit"].squeeze()}')

print('\nALL CHECKS PASSED')
