"""
Testing script for DLF_IDR
"""
from run import DLF_run

DLF_run(model_name='DLF_IDR', dataset_name='mosi', is_tune=False, seeds=[1111], model_save_dir="./pt",
         res_save_dir="./result", log_dir="./log/LCEF", mode='test', is_training=False)
