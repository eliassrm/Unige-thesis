# Data notes — DeepSense 6G scenario 32 (Gate 2)

_Last updated: 3 Dec 2026_

## Source
- File: `Data/scenario-32/scenario32_dev.csv` + one 64-value power file per sample (`unit1_pwr_60ghz`)
- Raw files are never modified. All derived files go in `scenario-[num]/derived/`.

## Hardware (from DeepSense papers)
- RSU receiver: 16-element uniform linear phased array, 60 GHz
- Oversampled codebook of 64 receive beams, about −45° to +45° azimuth
- Vehicle transmits with a single antenna

## Size and structure
- 3,235 samples × 64 beams
- 15 passes (`seq_index`), 104–405 samples each (median 184)
- Rows are already in time order (`index` increasing)
- Sampling about 10 Hz (~0.09 s between samples) — confirm with time-gap check

## Units
- Power values positive, 0.116–0.761 → treated as **linear relative power**
- Converted to dB as `10*log10(P)`; never call it dBm (uncalibrated)
- Minimum ≈ 0.11 is probably the noise floor
- CHECK: power or amplitude (8 dB range if power, 16 dB if amplitude)

## Beam numbering
- `unit1_beam` counts **1–64** (verified: argmax+1 matches 100%)
- In Python: beam b = column `b-1`. Neighbour code must respect this.

## Timestamps
- `time_stamp` is **UTC time of day**, format `hh:mm:ss-ffffff` (microseconds)
- Parse with `pd.to_datetime(..., format='%H:%M:%S-%f')`
- No date → a session crossing midnight UTC gives a negative dt. Check for it.
- Session: 01:22:30 → 01:51:17 UTC (~29 min, 18:22–18:51 Arizona); no midnight crossing
- All 15 passes are from this one session → passes are not independent days;
  scenario 33 is the real generalization test
- ~5 min of recorded samples within ~29 min → ~1.5 min between passes

## Missing values
- 21 of 3,235 samples (0.65%) have NaN beam readings
  - 15 miss 1 beam, 1 misses 3, 5 miss 9; spread over 32 beams and 7 passes
  - Small cluster: rows 2584, 2585, 2587 (one pass, ~0.3 s)
- **Excluded** from fitting and evaluation via `scenario-[num]/derived/excluded_rows.csv`
- Never set to 0 or the floor (would look like a fake blockage)
- Each excluded row = a gap: rates of change restart after it

## Segments
- New segment at: every new pass, right after every excluded row, and at time gaps > 2× median
- Currently 36 segments (15 passes + 21 excluded rows), before the time-gap check
- Rates of change (`adot`) computed only within one segment

## Splits (planned, not done yet)
- Hold back the whole pass with real event 2 (final check only)
- Event 1's pass = development pass; event window excluded from training
- Remaining passes: ~60/20/20 by pass, chronological → about 8 train / 3 val / 2 test
- Split by pass, never by sample
- Test set is small → results descriptive; scenario 33 = frozen transfer test
- CHECK: events 1 and 2 are both in scenario 32, in different passes

## Other columns (offline only, never at runtime)
- `unit1_beam`, `unit1_max_pwr`: DeepSense's best beam and its power (labels/checks)
- `unit2_loc`, `unit2_spd_over_grnd_kmph`: vehicle GPS position and speed
- `unit2_num_sats`, `unit2_mode_fix_type`, `unit2_pdop/hdop/vdop`: GPS quality
  → use to flag unreliable GPS when GPS is used offline (injection geometry, GPS reference, D6)

## Rules (never break)
1. Split by pass, not by sample
2. Fit every transformation (dB floor, PCA, clustering, thresholds) on training passes only
3. Never normalise a row by its own maximum
4. The model never sees unmeasured beams; GPS and the full row are offline only
5. Never tune on test passes
6. All methods use the same exclusion list and the same rows

## Open checks
- [ ] Time-gap check: median dt, big gaps, negative dt
- [ ] Row and `seq_index` of real events 1 and 2
- [ ] Are any excluded rows inside or next to an event window?
- [ ] Power vs amplitude
