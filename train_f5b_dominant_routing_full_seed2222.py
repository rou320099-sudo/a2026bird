"""
Second full-seed validation for F5b dynamic dominant-modality routing fusion.

This keeps the F5b configuration unchanged and only changes the seed/output
directories, so it can test stability without overwriting the first full run.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F5b-dominant-routing-full-s2222'

F5B_CONFIG = {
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
    'use_dynamic_dominant_routing_fusion': True,
    'ddrf_hidden_dim': 50,
    'ddrf_num_heads': 5,
    'ddrf_temperature': 0.7,
    'ddrf_text_prior': 0.0,
    'ddrf_dropout': 0.1,
}


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[2222],
        model_save_dir=f'./pt/innovation/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/innovation/{EXPERIMENT_NAME}',
        log_dir=f'./log/innovation/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config=F5B_CONFIG,
    )
