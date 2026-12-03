from pathlib import Path
import numpy as np
import pandas as pd

# --- A. Find folders and load data ---
project_root = Path(__file__).resolve().parents[2]
data_dir = project_root / 'Data' / 'scenario-32'
out_dir = project_root / 'Data' / 'scenario-32-derived'
out_dir.mkdir(exist_ok=True)

df = pd.read_csv(data_dir / 'scenario32_dev.csv')
P = np.stack([np.loadtxt(data_dir / f) for f in df['unit1_pwr_60ghz']])
print('shape:', P.shape)

# --- B. Is the row order right? ---
print('rows in DeepSense index order:', df['index'].is_monotonic_increasing)
print(df['time_stamp'].head(3).tolist())
