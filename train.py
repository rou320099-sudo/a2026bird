"""
Training script for DLF_IDR (IDR: Interact-Decompose-Refine)
"""
from run import DLF_run

if __name__ == '__main__':
    DLF_run(model_name='DLF_IDR', dataset_name='mosi', is_tune=False, seeds=[1111], model_save_dir="./pt",
         res_save_dir="./result", log_dir="./log/LCEF", mode='train', is_training=True)
