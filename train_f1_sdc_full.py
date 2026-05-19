"""
Full training for F1: stable disentanglement contrastive loss.
Run only if the fast screening result is promising.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F1-sdc-full'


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
            'use_stable_disentangle_loss': True,
            'loss_sdc_weight': 0.02,
            'sdc_shared_weight': 1.0,
            'sdc_specific_weight': 0.5,
            'sdc_temperature': 0.2,
        },
    )
