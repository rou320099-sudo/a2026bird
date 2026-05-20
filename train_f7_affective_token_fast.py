"""
Fast screening for F7: affective semantic token fusion.

F7 follows the DEVA/MEMMI-inspired route: nonverbal features are condensed into
learnable affective semantic tokens, and the text feature reads those tokens
before final fusion.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F7-affective-token-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

F7_CONFIG = {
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
    'use_affective_semantic_token_fusion': True,
    'astf_num_tokens': 4,
    'astf_num_heads': 5,
    'astf_hidden_dim': 50,
    'astf_dropout': 0.1,
    'astf_residual_alpha': 0.8,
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
            **F7_CONFIG,
        },
    )
