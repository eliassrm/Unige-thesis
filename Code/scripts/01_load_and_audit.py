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

# --- C. Rows with missing beams ---
nan_row = np.isnan(P).any(axis=1)

# --- D. Duplicates: same timestamp and same 64-beam vector as the row before ---
t = pd.to_datetime(df['time_stamp'], format='%H:%M:%S-%f')
dt = t.diff().dt.total_seconds().to_numpy()
same_vec = np.r_[False, [np.array_equal(P[i], P[i - 1], equal_nan=True) for i in range(1, len(P))]]
cand = np.where((dt == 0) | same_vec)[0]          # show either match, exclude only both
spd = df['unit2_spd_over_grnd_kmph'].to_numpy()
pairs = pd.DataFrame({
    'first_row': cand - 1,
    'second_row': cand,
    'dt_s': dt[cand],
    'max_abs_diff': [np.nanmax(np.abs(P[r] - P[r - 1])) for r in cand],
    'speed_first_kmph': spd[cand - 1],
    'speed_second_kmph': spd[cand],
})
print(len(pairs), 'candidate duplicate pairs:')
print(pairs.to_string(index=False))
dup = (dt == 0) & same_vec                         # keep the first row, exclude the second

# --- E. Save excluded rows (one line per row, reasons joined) ---
reasons = {
    'missing beam reading (NaN)': nan_row,
    'duplicate beam reading (same timestamp)': dup,
}
valid = ~(nan_row | dup)
bad_rows = np.where(~valid)[0]
excl = pd.DataFrame({
    'row': bad_rows,
    'index': df.loc[bad_rows, 'index'].values,
    'seq_index': df.loc[bad_rows, 'seq_index'].values,
    'n_missing': np.isnan(P[bad_rows]).sum(axis=1),
    'reason': ['; '.join(k for k, m in reasons.items() if m[r]) for r in bad_rows],
})
excl.to_csv(out_dir / 'excluded_rows.csv', index=False)
for k, m in reasons.items():
    print(f'{k}: {m.sum()}')
print(len(excl), 'rows excluded of', len(P))

# --- F. Beam numbering check ---
ok = valid
print('beams numbered 1-64:', (P[ok].argmax(1) + 1 == df.loc[ok, 'unit1_beam']).mean())
print('beams numbered 0-63:', (P[ok].argmax(1) == df.loc[ok, 'unit1_beam']).mean())
print('passes:', df['seq_index'].nunique())
print('samples per pass:\n', df.groupby('seq_index').size().describe())
