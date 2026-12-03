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

# --- C. Mark and save rows with missing beams ---
valid = ~np.isnan(P).any(axis=1)
bad_rows = np.where(~valid)[0]
excl = pd.DataFrame({
    'row': bad_rows,
    'index': df.loc[bad_rows, 'index'].values,
    'seq_index': df.loc[bad_rows, 'seq_index'].values,
    'n_missing': np.isnan(P[bad_rows]).sum(axis=1),
    'reason': 'missing beam reading (NaN)',
})
excl.to_csv(out_dir / 'excluded_rows.csv', index=False)
print(len(excl), 'rows excluded of', len(P))

# --- D. Segments: where rates of change must restart ---
new_pass = df['seq_index'].ne(df['seq_index'].shift()).to_numpy()
after_bad = np.r_[False, ~valid[:-1]]
seg_id = np.cumsum(new_pass | after_bad)
print('passes:', df['seq_index'].nunique(), '| segments:', seg_id.max())

# --- E. Beam numbering check ---
ok = valid
print('beams numbered 1-64:', (P[ok].argmax(1) + 1 == df.loc[ok, 'unit1_beam']).mean())
print('beams numbered 0-63:', (P[ok].argmax(1) == df.loc[ok, 'unit1_beam']).mean())
print('samples per pass:\n', df.groupby('seq_index').size().describe())

