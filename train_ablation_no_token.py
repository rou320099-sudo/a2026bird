"""
Run R3-G1 ablation: disable TokenAlignment while keeping CausalGateFusion.
"""
from run import DLF_run


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir='./pt/ablation/R3-G1-no-token',
        res_save_dir='./result/ablation/R3-G1-no-token',
        log_dir='./log/ablation/R3-G1-no-token',
        mode='train',
        is_training=True,
        config={
            'use_token_alignment': False,
        },
    )
