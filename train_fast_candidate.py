"""
Fast screening entrypoint for candidate modules.

Use this script to reject clearly weak ideas before spending hours on a
full MOSEI run. Keep final reported experiments on the normal full-run
scripts.
"""
from run import DLF_run


CANDIDATE_NAME = 'F0-r4-fast-baseline'
CANDIDATE_CONFIG = {
    # Add future candidate switches here, for example:
    # 'use_new_module': True,
    # 'new_module_weight': 0.05,
}

FAST_CONFIG = {
    # Fast screening controls. These defaults do not affect train.py.
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir=f'./pt/fast/{CANDIDATE_NAME}',
        res_save_dir=f'./result/fast/{CANDIDATE_NAME}',
        log_dir=f'./log/fast/{CANDIDATE_NAME}',
        mode='train',
        is_training=True,
        config={
            **FAST_CONFIG,
            **CANDIDATE_CONFIG,
        },
    )
