"""
Run R3-G2 ablation: disable CausalGateFusion and use the fallback concat fusion.
"""
from run import DLF_run


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir='./pt/ablation/R3-G2-no-causal',
        res_save_dir='./result/ablation/R3-G2-no-causal',
        log_dir='./log/ablation/R3-G2-no-causal',
        mode='train',
        is_training=True,
        config={
            'use_token_alignment': True,
            'use_causal_gate_fusion': False,
        },
    )
