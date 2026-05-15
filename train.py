"""
Training script for DLF_IDR (LCEF: Language-Centric Enhancement Fusion)

Usage:
    python train.py --model DLF_IDR --dataset mosi --mode train
    python train.py --model DLF_IDR --dataset mosei --mode train
    python train.py --model DLF_IDR --dataset mosi --mode test
"""
import argparse
from run import DLF_run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LCEF Training/Testing')
    parser.add_argument('--model', type=str, default='DLF_IDR', help='Model name')
    parser.add_argument('--dataset', type=str, default='mosi', choices=['mosi', 'mosei'],
                        help='Dataset name (mosi or mosei)')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'],
                        help='Run mode')
    parser.add_argument('--seed', type=int, default=1111, help='Random seed')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device id')
    args = parser.parse_args()

    DLF_run(
        model_name=args.model,
        dataset_name=args.dataset,
        is_tune=False,
        seeds=[args.seed],
        model_save_dir="./pt",
        res_save_dir="./result",
        log_dir="./log/LCEF",
        mode=args.mode,
        is_training=(args.mode == 'train'),
        gpu_ids=[args.gpu],
    )
