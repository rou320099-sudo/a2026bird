import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import gc
import logging
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from config import get_config_regression
from data_loader import MMDataLoader
from trains import ATIO
from utils import assign_gpu, setup_seed
from trains.singleTask.model import DLF
import sys

from datetime import datetime      
now = datetime.now()
format = "%Y/%m/%d %H:%M:%S"
formatted_now = now.strftime(format)
formatted_now = str(formatted_now)+" - "

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"
logger = logging.getLogger('MMSA')

def _set_logger(log_dir, model_name, dataset_name, verbose_level):

    # base logger
    log_file_path = Path(log_dir) / f"{model_name}-{dataset_name}.log"
    logger = logging.getLogger('MMSA')
    logger.setLevel(logging.DEBUG)

    # file handler
    fh = logging.FileHandler(log_file_path)
    fh_formatter = logging.Formatter('%(asctime)s - %(name)s [%(levelname)s] - %(message)s')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fh_formatter)
    logger.addHandler(fh)

    # stream handler
    stream_level = {0: logging.ERROR, 1: logging.INFO, 2: logging.DEBUG}
    ch = logging.StreamHandler()
    ch.setLevel(stream_level[verbose_level])
    ch_formatter = logging.Formatter('%(name)s - %(message)s')
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)

    return logger


def DLF_run(
    model_name, dataset_name, config=None, config_file="", seeds=[], is_tune=False,
    tune_times=500, feature_T="", feature_A="", feature_V="",
    model_save_dir="", res_save_dir="", log_dir="",
    gpu_ids=[0], num_workers=1, verbose_level=1, mode = '', is_training = False 
):
    # Initialization
    model_name = model_name.upper()
    dataset_name = dataset_name.lower()
    
    if config_file != "":
        config_file = Path(config_file)
    else: # use default config files
        config_file = Path(__file__).parent / "config" / "config.json"
    if not config_file.is_file():
        raise ValueError(f"Config file {str(config_file)} not found.")
    if model_save_dir == "":
        model_save_dir = Path.home() / "MMSA" / "saved_models"
    model_save_dir = Path(model_save_dir)
    model_save_dir.mkdir(parents=True, exist_ok=True)
    if res_save_dir == "":
        res_save_dir = Path.home() / "MMSA" / "results"
    res_save_dir = Path(res_save_dir)
    res_save_dir.mkdir(parents=True, exist_ok=True)
    if log_dir == "":
        log_dir = Path.home() / "MMSA" / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    seeds = seeds if seeds != [] else [1111, 1112, 1113, 1114, 1115]
    logger = _set_logger(log_dir, model_name, dataset_name, verbose_level)


    args = get_config_regression(model_name, dataset_name, config_file)
    args.is_training = is_training
    args.mode = mode # train or test
    base_model_name = f"{args['model_name']}-{args['dataset_name']}"
    args['model_save_path_loss'] = str(model_save_dir / f"{base_model_name}-best-loss.pth")
    args['model_save_path_composite'] = str(model_save_dir / f"{base_model_name}-best-composite.pth")
    args['model_save_path'] = args['model_save_path_loss']
    args['model_save_dir'] = str(model_save_dir)
    args['res_save_dir'] = str(res_save_dir)
    args['log_dir'] = str(log_dir)
    args['device'] = assign_gpu(gpu_ids)
    args['train_mode'] = 'regression'
    print(f"[路径配置] 模型保存路径: {args['model_save_path']}")
    print(f"[路径配置] 日志目录: {args['log_dir']}")
    print(f"[路径配置] 结果目录: {args['res_save_dir']}")
    args['feature_T'] = feature_T
    args['feature_A'] = feature_A
    args['feature_V'] = feature_V
    if config:
        args.update(config)
    if getattr(args, 'checkpoint_strategy', 'loss') == 'composite':
        args['model_save_path'] = args['model_save_path_composite']
    else:
        args['model_save_path'] = args['model_save_path_loss']


    res_save_dir = Path(res_save_dir) / "normal"
    res_save_dir.mkdir(parents=True, exist_ok=True)
    model_results = []
    for i, seed in enumerate(seeds):
        setup_seed(seed)
        args['cur_seed'] = i + 1
        result = _run(args, num_workers, is_tune)
        model_results.append(result)
    if args.is_training:
        criterions = list(model_results[0].keys())
        # save result to csv
        csv_file = res_save_dir / f"{dataset_name}.csv"
        if csv_file.is_file():
            df = pd.read_csv(csv_file)
        else:
            df = pd.DataFrame(columns=["Time"]+["Model"] + criterions)
        # save results
        res = [model_name]
        for c in criterions:
            values = [r[c] for r in model_results]
            mean = round(np.mean(values)*100, 2)
            std = round(np.std(values)*100, 2)
            res.append((mean, std))
        
        res = [formatted_now]+res
        df.loc[len(df)] = res
        try:
            df.to_csv(csv_file, index=None)
            logger.info(f"Results saved to {csv_file}.")
        except PermissionError:
            # Windows下CSV文件可能被Excel等程序占用，尝试另存为带时间戳的备用文件
            import time
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            fallback_file = res_save_dir / f"{dataset_name}_{timestamp}.csv"
            df.to_csv(fallback_file, index=None)
            logger.warning(f"无法写入 {csv_file} (文件被占用)，已保存至备用文件: {fallback_file}")
            print(f"[警告] 无法写入 {csv_file}，结果已保存至: {fallback_file}")


def _run(args, num_workers=4, is_tune=False, from_sena=False): 

    dataloader = MMDataLoader(args, num_workers)

    if args.is_training:
        print("training for DLF")
        model_DLF = getattr(DLF, 'DLF')(args)
        model_DLF = model_DLF.cuda()
        model = [model_DLF]         
    else:
        print("testing phase for DLF")
        model = getattr(DLF, 'DLF')(args)
        model = model.cuda()

    trainer = ATIO().getTrain(args)


    #test
    if args.mode == 'test':
        model.load_state_dict(torch.load(args['model_save_path']), strict=False)
        results = trainer.do_test(model, dataloader['test'], mode="TEST")
        sys.stdout.flush()
        input('[Press Any Key to start another run]')
    #train
    else:
        epoch_results = trainer.do_train(model, dataloader, return_epoch_results=from_sena)
        logger.info("Reloading best checkpoint for final evaluation: %s", args['model_save_path'])
        model[0].load_state_dict(torch.load(args['model_save_path']), strict=False)

        results = trainer.do_test(model[0], dataloader['test'], mode="BEST-RELOAD TEST")

        del model
        torch.cuda.empty_cache()
        gc.collect()
        time.sleep(1)
    return results
