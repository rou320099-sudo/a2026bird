"""
Full-training entrypoint for the B1 + F3b candidate.

This keeps the validated B1 settings for CG-MI fusion and token alignment,
keeps the unstable MI constraint disabled, and promotes the best F3 fast
screening variant: dynamic quality fusion with modality dropout.
"""
from run import DLF_run


EXPERIMENT_NAME = 'B1-F3b-dqf-dropout-full'

B1_F3B_CONFIG = {
    'use_cg_mi_fusion': True,
    'use_mi_constraint': False,
    'use_token_alignment': True,
    'use_causal_gate_fusion': False,
    'use_stable_disentangle_loss': False,
    'use_sentiment_intensity_loss': False,
    'use_dynamic_quality_fusion': True,
    'dqf_hidden_dim': 50,
    'dqf_temperature': 1.0,
    'dqf_disagreement_scale': 0.5,
    'dqf_text_prior': 0.1,
    'dqf_use_logit_disagreement': True,
    'dqf_residual_alpha': 1.0,
    'dqf_modality_dropout': True,
    'dqf_modality_dropout_prob': 0.15,
    'use_quality_uncertainty_loss': False,
    'use_text_audio_homogeneity_loss': False,
    'use_text_vision_complement_gate': False,
}


if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir=f'./pt/innovation/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/innovation/{EXPERIMENT_NAME}',
        log_dir=f'./log/innovation/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config=B1_F3B_CONFIG,
    )
