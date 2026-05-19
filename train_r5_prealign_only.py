"""
Run R5 ablation:
- LFA pre-token alignment only
- No reliability residual fusion
"""
from run import DLF_run


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir='./pt/r5/R5-prealign-only',
        res_save_dir='./result/r5/R5-prealign-only',
        log_dir='./log/r5/R5-prealign-only',
        mode='train',
        is_training=True,
        config={
            'use_cg_mi_fusion': True,
            'use_mi_constraint': False,
            'use_token_alignment': False,
            'use_lfa_token_prealign': True,
            'token_align_alpha': 0.2,
            'use_causal_gate_fusion': False,
            'use_reliability_residual_fusion': False,
        },
    )
