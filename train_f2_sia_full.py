"""
Full training for F2: sentiment intensity-aware calibration loss.
Run only if the fast screening result is promising.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F2-sia-full'


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir=f'./pt/innovation/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/innovation/{EXPERIMENT_NAME}',
        log_dir=f'./log/innovation/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config={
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
        },
    )
