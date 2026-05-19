"""
Full-training entrypoint for B1 strong R4 standard baseline.

B1 keeps the validated CG-MI Fusion, TokenAlignment, and CausalGateFusion
switches enabled, while keeping the unstable MI constraint disabled.
"""
from run import DLF_run


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir='./pt/baseline/B1-strong-r4-standard',
        res_save_dir='./result/baseline/B1-strong-r4-standard',
        log_dir='./log/baseline/B1-strong-r4-standard',
        mode='train',
        is_training=True,
        config={
            'use_cg_mi_fusion': True,
            'use_mi_constraint': False,
            'use_token_alignment': True,
            'use_causal_gate_fusion': True,
        },
    )
