"""
Fast screening for F3c: dynamic quality fusion with quality supervision.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F3c-dqf-uncertainty-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

DQF_UNCERTAINTY_CONFIG = {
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
    'dqf_modality_dropout': False,
    'use_quality_uncertainty_loss': True,
    'loss_quality_uncertainty_weight': 0.02,
    'quality_uncertainty_temperature': 0.5,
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
            **DQF_UNCERTAINTY_CONFIG,
        },
    )
