import sys
sys.path.insert(0, '.')
from pathlib import Path
from config import get_config_regression

config_file = Path(__file__).parent / "config" / "config.json"
args = get_config_regression('DLF', 'mosi', config_file)
print(f'Config: dst_feature_dim_nheads={args.dst_feature_dim_nheads}, nlevels={args.nlevels}')

from trains.singleTask.model.DLF import DLF
model = DLF(args)
total_params = sum(p.numel() for p in model.parameters())
print(f'Model initialized OK, total params: {total_params}')