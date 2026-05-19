"""
Fast screening for F4a: text-audio homogeneity alignment.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F4a-ta-homo-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

F4A_CONFIG = {
    'use_cg_mi_fusion': True,
    'use_mi_constraint': False,
    'use_token_alignment': True,
    'use_causal_gate_fusion': True,
    'use_stable_disentangle_loss': False,
    'use_sentiment_intensity_loss': False,
    'use_dynamic_quality_fusion': False,
    'use_quality_uncertainty_loss': False,
    'use_text_audio_homogeneity_loss': True,
    'loss_ta_homogeneity_weight': 0.03,
    'ta_homogeneity_temperature': 0.2,
    'ta_homogeneity_contrastive_weight': 0.5,
    'use_text_vision_complement_gate': False,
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
            **F4A_CONFIG,
        },
    )
