"""
Fast screening for F2: sentiment intensity-aware calibration loss.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F2-sia-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

SIA_CONFIG = {
    'use_cg_mi_fusion': True,
    'use_mi_constraint': False,
    'use_token_alignment': True,
    'use_causal_gate_fusion': True,
    'use_stable_disentangle_loss': False,
    'use_sentiment_intensity_loss': True,
    'loss_sia_weight': 0.05,
    'sia_label_scale': 3.0,
    'sia_intensity_alpha': 0.5,
    'sia_polarity_weight': 0.5,
    'sia_polarity_margin': 0.1,
    'sia_polarity_threshold': 0.1,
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
            **SIA_CONFIG,
        },
    )
