"""
Default full-training script for the F10 clean DLF mainline.
"""
from run import DLF_run

if __name__ == '__main__':
    DLF_run(
        model_name='DLF',
        dataset_name='mosei',
        is_tune=False,
        seeds=[1111],
        model_save_dir='./pt/innovation/F10-clean-mainline',
        res_save_dir='./result/innovation/F10-clean-mainline',
        log_dir='./log/innovation/F10-clean-mainline',
        mode='train',
        is_training=True,
    )
