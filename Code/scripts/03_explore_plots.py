from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

project_root = Path(__file__).resolve().parents[2]
data_dir = project_root / 'Data' / 'scenario-32'
out_dir = project_root / 'Data' / 'scenario-32-derived'
plot_dir = out_dir / 'plots'; plot_dir.mkdir(exist_ok=True)

df = pd.read_csv(data_dir / 'scenario32_dev.csv')
P = np.stack([np.loadtxt(data_dir / f) for f in df['unit1_pwr_60ghz']])
seg = pd.read_csv(out_dir / 'segments.csv')          # from 02
valid = seg['valid'].to_numpy()
pdb = 10 * np.log10(P)                                # NaNs stay NaN (shown blank)
passes = df['seq_index'].unique()

def show(name):
    plt.tight_layout(); plt.savefig(plot_dir / name, dpi=150); plt.show()

# 1. All data at once: every sample (left to right) x every beam (bottom to top)
plt.figure(figsize=(11, 4))
plt.imshow(pdb.T, aspect='auto', origin='lower', extent=[0, len(df), 1, 64])
for r in np.where(np.diff(df['seq_index']) != 0)[0]:
    plt.axvline(r + 0.5, color='w', lw=0.6)          # pass boundaries
plt.colorbar(label='power (dB, relative)')
plt.xlabel('sample'); plt.ylabel('beam'); plt.title('All 15 passes (white lines = pass boundaries)')
show('1_all_passes_heatmap.png')

# 2. One pass up close: the bright band is the strongest beam moving as the car drives by
k = passes[0]                                         # change to look at other passes
rows = np.where(df['seq_index'] == k)[0]
plt.figure(figsize=(9, 4))
plt.imshow(pdb[rows].T, aspect='auto', origin='lower', extent=[0, len(rows), 1, 64])
plt.plot(np.arange(len(rows)), df.loc[rows, 'unit1_beam'], 'r.', ms=3, label='best beam')
plt.colorbar(label='power (dB, relative)'); plt.legend(loc='upper right')
plt.xlabel('sample within pass'); plt.ylabel('beam'); plt.title(f'Pass {k}')
show('2_one_pass_heatmap.png')

# 3. Three snapshots of that pass: what one 64-beam vector looks like
plt.figure(figsize=(9, 3.5))
for frac, lab in [(0.1, 'start'), (0.5, 'middle'), (0.9, 'end')]:
    r = rows[int(frac * (len(rows) - 1))]
    plt.plot(np.arange(1, 65), pdb[r], marker='.', label=f'{lab} (row {r})')
plt.xlabel('beam'); plt.ylabel('power (dB, relative)'); plt.legend()
plt.title(f'Pass {k}: single sweeps at start, middle, end')
show('3_snapshots.png')

# 4. Best beam over time for every pass: do passes look alike?
plt.figure(figsize=(9, 4))
for k2 in passes:
    rr = np.where(df['seq_index'] == k2)[0]
    plt.plot(np.arange(len(rr)) * 0.1, df.loc[rr, 'unit1_beam'], lw=0.8)
plt.xlabel('time in pass (s, approx.)'); plt.ylabel('best beam')
plt.title('Best beam vs time, one line per pass')
show('4_best_beam_all_passes.png')

# 5. Distribution of power values: where is the noise floor?
plt.figure(figsize=(7, 3.5))
plt.hist(pdb[valid].ravel(), bins=100)
plt.xlabel('power (dB, relative)'); plt.ylabel('count')
plt.title('All beam powers (the tall left peak is likely the noise floor)')
show('5_power_histogram.png')

# 6. Pass lengths and sampling interval
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].bar(range(len(passes)), df.groupby('seq_index').size().loc[passes])
ax[0].set_xticks(range(len(passes)), passes); ax[0].set_xlabel('seq_index'); ax[0].set_ylabel('samples')
ax[0].set_title('Samples per pass')
ax[1].hist(seg['dt_s'].dropna(), bins=60)
ax[1].set_xlabel('time between samples (s)'); ax[1].set_title('Sampling interval')
show('6_pass_lengths_and_dt.png')
