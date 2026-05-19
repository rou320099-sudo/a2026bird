"""
Run R3-G3 ablation: disable the whole CG-MI-Fusion branch.
"""
from run import DLF_run


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir='./pt/ablation/R3-G3-no-cg',
        res_save_dir='./result/ablation/R3-G3-no-cg',
        log_dir='./log/ablation/R3-G3-no-cg',
        mode='train',
        is_training=True,
        config={
            'use_cg_mi_fusion': False,
        },
    )
