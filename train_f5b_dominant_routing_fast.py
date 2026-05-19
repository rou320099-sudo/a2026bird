"""
Fast screening for F5b: dynamic dominant-modality routing fusion.

F5b tests one aggressive architecture-level route. If it does not clearly beat
the fast B1 reference, stop this line and switch to a different method family.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F5b-dominant-routing-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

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
        seeds=[1111],
        model_save_dir=f'./pt/fast/{EXPERIMENT_NAME}',
        res_save_dir=f'./result/fast/{EXPERIMENT_NAME}',
        log_dir=f'./log/fast/{EXPERIMENT_NAME}',
        mode='train',
        is_training=True,
        config={
            **FAST_CONFIG,
            **F5B_CONFIG,
        },
    )
