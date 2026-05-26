"""
Full-training entrypoint for F11 evidence conflict modeling on MOSEI.

This uses three random seeds and keeps the original DLF training strategy while
adding conservative evidence-conflict constraints for the larger MOSEI split.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F11-evidence-conflict-mosei'

F11_MOSEI_CONFIG = {
    'use_original_dlf_training': True,
    'early_stop': 10,
    'update_epochs': 10,
    'nlevels': 2,
    'text_dropout': 0.1,
    'attn_dropout_a': 0.0,
    'attn_dropout_v': 0.0,
    'batch_size': 32,
    'learning_rate': 0.0001,
    'weight_decay': 0.005,
    'grad_clip': 0.5,
    'patience': 7,
    'use_token_alignment': True,
    'use_core_lfa_upgrade': True,
    'clfa_num_heads': 5,
    'clfa_hidden_dim': 50,
    'clfa_dropout': 0.1,
    'clfa_text_alpha': 0.5,
    'clfa_nonverbal_alpha': 0.8,
    'use_evidence_conflict': True,
    'conflict_summary_dim': 50,
    'conflict_hidden_dim': 100,
    'conflict_dropout': 0.1,
    'conflict_delta_scale': 0.4,
    'conflict_gate_scale': 0.8,
    'conflict_language_prior': 0.2,
    'conflict_reliability_temperature': 1.0,
    'conflict_route_temperature': 0.8,
    'loss_recon_weight': 0.1,
    'loss_s_sr_weight': 0.1,
    'loss_sim_weight': 0.01,
    'loss_orth_weight': 0.01,
    'loss_conflict_weight': 0.015,
    'loss_reliability_weight': 0.015,
    'loss_evidence_weight': 0.05,
    'loss_route_entropy_weight': 0.001,
    'loss_polarity_weight': 0.02,
    'loss_task_all_weight': 1.0,
    'loss_task_c_weight': 1.0,
    'loss_task_l_hetero_weight': 3.0,
    'loss_task_v_hetero_weight': 1.0,
    'loss_task_a_hetero_weight': 1.0,
}


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111, 1112, 1113],
        model_save_dir=f'./pt/innovation/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/innovation/{EXPERIMENT_NAME}',
        log_dir=f'./log/innovation/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config=F11_MOSEI_CONFIG,
    )
