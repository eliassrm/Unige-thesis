from pathlib import Path

import pandas as pd
import numpy as np

project_root = Path(__file__).resolve().parents[2]
data_dir = project_root / 'Data' / 'scenario-32'

df = pd.read_csv(data_dir / 'scenario32_dev.csv')

print(df['time_stamp'].iloc[0], '→', df['time_stamp'].iloc[-1])

print(df.columns)

P = np.stack([np.loadtxt(data_dir / f) for f in df['unit1_pwr_60ghz']])

print(P.shape, np.nanmin(P), np.nanmax(P))
print('NaN values:', np.isnan(P).sum())

bad = np.isnan(P)
rows = np.where(bad.any(1))[0]
print('rows with NaN:', len(rows), rows)
print('NaNs per bad row:', bad[rows].sum(1))
print('beams affected:', np.unique(np.where(bad)[1]))
print('passes affected:', df.loc[rows, 'seq_index'].unique())
# print(P[2585])



