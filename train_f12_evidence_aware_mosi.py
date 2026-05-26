"""
Full-training entrypoint for F12 evidence-aware DLF on MOSI.

F12 turns evidence conflict into a control signal for disentanglement,
language-guided enhancement, and final evidence routing.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F12-evidence-aware-mosi'

F12_MOSI_CONFIG = {
    'use_original_dlf_training': True,
    'early_stop': 10,
    'update_epochs': 10,
    'nlevels': 2,
    'text_dropout': 0.5,
    'attn_dropout_v': 0.0,
    'weight_decay': 0.005,
    'use_token_alignment': True,
    'use_core_lfa_upgrade': True,
    'clfa_num_heads': 5,
    'clfa_hidden_dim': 50,
    'clfa_dropout': 0.1,
    'clfa_text_alpha': 0.5,
    'clfa_nonverbal_alpha': 0.8,
    'use_evidence_aware_flow': True,
    'eaf_hidden_dim': 100,
    'eaf_dropout': 0.15,
    'eaf_disentangle_gate_scale': 0.15,
    'eaf_enhance_gate_scale': 0.25,
    'eaf_language_prior': 0.25,
    'eaf_separation_margin': 0.5,
    'use_evidence_conflict': True,
    'conflict_summary_dim': 50,
    'conflict_hidden_dim': 100,
    'conflict_dropout': 0.15,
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
    'loss_route_entropy_weight': 0.002,
    'loss_polarity_weight': 0.03,
    'loss_early_conflict_weight': 0.01,
    'loss_early_disentangle_weight': 0.005,
    'loss_task_all_weight': 1.0,
    'loss_task_c_weight': 1.0,
    'loss_task_l_hetero_weight': 3.0,
    'loss_task_v_hetero_weight': 1.0,
    'loss_task_a_hetero_weight': 1.0,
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
        config=F12_MOSI_CONFIG,
    )
