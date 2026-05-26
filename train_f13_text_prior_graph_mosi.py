"""
Full-training entrypoint for F13 text-prior evidence graph DLF on MOSI.

F13 replaces the early pair-MLP evidence flow with a text-anchored modality
graph, then reuses the graph reliability as a prior for late evidence routing.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F13-text-prior-graph-mosi'

F13_MOSI_CONFIG = {
    'use_original_dlf_training': True,
    'checkpoint_strategy': 'composite',
    'checkpoint_acc7_weight': 0.25,
    'checkpoint_acc5_weight': 0.15,
    'checkpoint_acc2_weight': 0.25,
    'checkpoint_f1_weight': 0.25,
    'checkpoint_corr_weight': 0.10,
    'checkpoint_mae_weight': 0.10,
    'checkpoint_loss_weight': 0.05,
    'early_stop': 10,
    'update_epochs': 10,
    'nlevels': 2,
    'text_dropout': 0.5,
    'attn_dropout_v': 0.0,
    'weight_decay': 0.005,
    'use_token_alignment': False,
    'use_core_lfa_upgrade': True,
    'clfa_num_heads': 5,
    'clfa_hidden_dim': 50,
    'clfa_dropout': 0.1,
    'clfa_text_alpha': 0.5,
    'clfa_nonverbal_alpha': 0.8,
    'use_evidence_aware_flow': True,
    'use_text_prior_evidence_graph': True,
    'eaf_hidden_dim': 100,
    'eaf_dropout': 0.2,
    'eaf_disentangle_gate_scale': 0.12,
    'eaf_enhance_gate_scale': 0.18,
    'eaf_language_prior': 0.35,
    'eaf_nontext_edge_scale': 0.3,
    'eaf_reliability_temperature': 0.7,
    'eaf_separation_margin': 0.5,
    'use_evidence_conflict': True,
    'conflict_summary_dim': 50,
    'conflict_hidden_dim': 100,
    'conflict_dropout': 0.15,
    'conflict_delta_scale': 0.25,
    'conflict_gate_scale': 0.6,
    'conflict_language_prior': 0.2,
    'conflict_reliability_temperature': 0.8,
    'conflict_route_temperature': 0.75,
    'conflict_graph_route_scale': 0.7,
    'graph_target_temperature': 0.7,
    'loss_recon_weight': 0.1,
    'loss_s_sr_weight': 0.1,
    'loss_sim_weight': 0.01,
    'loss_orth_weight': 0.01,
    'loss_conflict_weight': 0.012,
    'loss_reliability_weight': 0.012,
    'loss_evidence_weight': 0.05,
    'loss_route_entropy_weight': 0.002,
    'loss_polarity_weight': 0.03,
    'loss_early_conflict_weight': 0.008,
    'loss_early_disentangle_weight': 0.003,
    'loss_graph_reliability_weight': 0.03,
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
        config=F13_MOSI_CONFIG,
    )
