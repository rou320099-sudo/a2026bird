"""
Full-training entrypoint for the current F10 mainline on MOSI.

This keeps the current strongest DLF route:
- TokenAlignment enabled
- Core LFA replacement enabled
"""
from run import DLF_run


EXPERIMENT_NAME = 'F10-core-lfa-full-mosi'

F10_MOSI_CONFIG = {
    'use_token_alignment': True,
    'use_core_lfa_upgrade': True,
    'clfa_num_heads': 5,
    'clfa_hidden_dim': 50,
    'clfa_dropout': 0.1,
    'clfa_text_alpha': 0.5,
    'clfa_nonverbal_alpha': 0.8,
}


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosi',
        is_tune=False,
        seeds=[1111],
        model_save_dir=f'./pt/innovation/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/innovation/{EXPERIMENT_NAME}',
        log_dir=f'./log/innovation/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config=F10_MOSI_CONFIG,
    )
