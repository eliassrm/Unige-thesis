from pathlib import Path
import numpy as np
import pandas as pd

# --- A. Find folders and load data ---
project_root = Path(__file__).resolve().parents[2]
data_dir = project_root / 'Data' / 'scenario-32'
out_dir = project_root / 'Data' / 'scenario-32-derived'

df = pd.read_csv(data_dir / 'scenario32_dev.csv')
excl = pd.read_csv(out_dir / 'excluded_rows.csv')     # from 01
valid = ~df.index.isin(excl['row'])

# --- B. Time in seconds since midnight UTC ---
t = pd.to_datetime(df['time_stamp'], format='%H:%M:%S-%f')
t_s = (t - t.dt.normalize()).dt.total_seconds().to_numpy()
# midnight guard: time_stamp has no date, so a step back of > 12 h means the day rolled over
step = np.diff(t_s, prepend=t_s[0])
wrap = step < -12 * 3600
t_s = t_s + 86400 * np.cumsum(wrap)
print('midnight wraps:', wrap.sum(), '| other negative steps:', ((step < 0) & ~wrap).sum())

# --- C. dt between consecutive valid rows within one pass (NaN at pass starts) ---
new_pass = df['seq_index'].ne(df['seq_index'].shift()).to_numpy()
pass_id = np.cumsum(new_pass)
dt_s = np.full(len(df), np.nan)
dt_s[valid] = pd.Series(t_s[valid]).groupby(pass_id[valid]).diff().to_numpy()
med = np.nanmedian(dt_s)
print(f'median dt: {med:.4f} s | min {np.nanmin(dt_s):.4f} | max {np.nanmax(dt_s):.4f}')

# --- D. Segments: new one at a pass boundary or where dt > 3x median ---
big = dt_s > 3 * med
seg_id = np.cumsum(new_pass | big)
print(f'dt > 3x median ({3 * med:.4f} s):', big.sum())
for r in np.where(big)[0]:
    print(f'  row {r} (seq {df["seq_index"].iloc[r]}): dt {dt_s[r]:.3f} s')
print('passes:', pass_id.max(), '| segments:', seg_id.max())

pd.DataFrame({
    'row': np.arange(len(df)),
    'index': df['index'],
    'seq_index': df['seq_index'],
    'seg_id': seg_id,
    'dt_s': dt_s,
    'valid': valid,
}).to_csv(out_dir / 'segments.csv', index=False)
