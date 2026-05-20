"""
Fast screening for F10: core LFA replacement.

F10 replaces DLF's original Language-Focused Attractor interaction path with a
language-guided core interaction module. The intervention is in the high-level
cross-modal block itself, not at the final fusion tail.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F10-core-lfa-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

F10_CONFIG = {
    'use_cg_mi_fusion': True,
    'use_mi_constraint': False,
    'use_token_alignment': True,
    'use_causal_gate_fusion': False,
    'use_stable_disentangle_loss': False,
    'use_sentiment_intensity_loss': False,
    'use_dynamic_quality_fusion': False,
    'use_quality_uncertainty_loss': False,
    'use_text_audio_homogeneity_loss': False,
    'use_text_vision_complement_gate': False,
    'use_dynamic_dominant_routing_fusion': False,
    'use_dynamic_modality_graph_fusion': False,
    'use_affective_semantic_token_fusion': False,
    'use_two_stage_denoise_complement': False,
    'use_core_lfa_upgrade': True,
    'clfa_num_heads': 5,
    'clfa_hidden_dim': 50,
    'clfa_dropout': 0.1,
    'clfa_text_alpha': 0.5,
    'clfa_nonverbal_alpha': 0.8,
}


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir=f'./pt/fast/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/fast/{EXPERIMENT_NAME}',
        log_dir=f'./log/fast/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config={
            **FAST_CONFIG,
            **F10_CONFIG,
        },
    )
