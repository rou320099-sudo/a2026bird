"""
Run R5 full innovation trial:
- Reliability-aware residual fusion
- LFA pre-token alignment
"""
from run import DLF_run


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir='./pt/r5/R5-full-reliability-prealign',
        res_save_dir='./result/r5/R5-full-reliability-prealign',
        log_dir='./log/r5/R5-full-reliability-prealign',
        mode='train',
        is_training=True,
        config={
            'use_cg_mi_fusion': True,
            'use_mi_constraint': False,
            'use_token_alignment': False,
            'use_lfa_token_prealign': True,
            'token_align_alpha': 0.2,
            'use_causal_gate_fusion': False,
            'use_reliability_residual_fusion': True,
            'reliability_hidden_dim': 32,
            'reliability_residual_alpha': 0.2,
        },
    )
