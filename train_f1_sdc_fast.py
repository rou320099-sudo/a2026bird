"""
Fast screening for F1: stable disentanglement contrastive loss.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F1-sdc-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

SDC_CONFIG = {
    'use_cg_mi_fusion': True,
    'use_mi_constraint': False,
    'use_token_alignment': True,
    'use_causal_gate_fusion': True,
    'use_stable_disentangle_loss': True,
    'loss_sdc_weight': 0.02,
    'sdc_shared_weight': 1.0,
    'sdc_specific_weight': 0.5,
    'sdc_temperature': 0.2,
}


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir=f'./pt/fast/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/fast/{EXPERIMENT_NAME}',
        log_dir=f'./log/fast/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config={
            **FAST_CONFIG,
            **SDC_CONFIG,
        },
    )
