"""
Full-training entrypoint for F11 evidence conflict modeling on MOSI.

This keeps the F10 CoreLFA route and adds a fusion-stage evidence conflict
module with diagnostics for conflict, reliability, and feature drift.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F11-evidence-conflict-mosi'

F11_MOSI_CONFIG = {
    'use_token_alignment': True,
    'use_core_lfa_upgrade': True,
    'clfa_num_heads': 5,
    'clfa_hidden_dim': 50,
    'clfa_dropout': 0.1,
    'clfa_text_alpha': 0.5,
    'clfa_nonverbal_alpha': 0.8,
    'use_evidence_conflict': True,
    'conflict_summary_dim': 50,
    'conflict_hidden_dim': 50,
    'conflict_dropout': 0.1,
    'conflict_delta_scale': 0.2,
    'conflict_gate_scale': 0.5,
    'loss_conflict_weight': 0.01,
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
        config=F11_MOSI_CONFIG,
    )
