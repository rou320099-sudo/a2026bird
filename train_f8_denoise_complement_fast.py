"""
Fast screening for F8: two-stage denoise-complement integration.

F8 is injected before reconstruction, low-level heads, LFA cross-modal attention,
and final fusion. It first denoises each modality sequence with sample-level
quality diagnosis, then complements audio/vision from text-guided context.
"""
from run import DLF_run


EXPERIMENT_NAME = 'F8-denoise-complement-fast'

FAST_CONFIG = {
    'train_sample_limit': 0.25,
    'early_stop': 2,
    'max_epochs': 6,
    'freeze_bert_layers': 12,
}

F8_CONFIG = {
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
    'use_two_stage_denoise_complement': True,
    'tdc_num_heads': 5,
    'tdc_hidden_dim': 50,
    'tdc_dropout': 0.1,
    'tdc_denoise_alpha': 0.5,
    'tdc_complement_alpha': 0.5,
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
            **F8_CONFIG,
        },
    )
