# The dataset

Schellenberger, S., Shi, K., Steigleder, T. *et al.* **A dataset of clinically recorded radar vital
signs with synchronised reference sensor signals.** *Sci Data* 7, 291 (2020).
Paper: <https://doi.org/10.1038/s41597-020-00629-5> · Data: <https://doi.org/10.6084/m9.figshare.12186516>
(licence CC-BY 4.0).

30 healthy subjects lying on a tilt table were recorded with a 24 GHz continuous-wave six-port radar
aimed at the chest. A Task Force Monitor (TFM, CNSystems) recorded the reference signals at the same
time. The data totals **135 recordings and 24.0 h**.

## Getting the files

```bash
make data          # = python scripts/download_data.py && python -m breathing_detection.preprocess
```

`scripts/download_data.py` asks the figshare API for the file list, downloads anything missing (with
resume and MD5 check), and extracts the `.mat` files to `data/raw/mat/GDNxxxx/`. All of `data/raw/`
is gitignored.

| figshare file | size | MD5 |
|---|---:|---|
| `additional_data.xlsx` (age, sex, height, weight, BMI per subject) | 21 kB | `1c8c32c9…` |
| `datasets_subject_01_to_10_scidata.zip` | 2.09 GB | `1376f77a…` |
| `datasets_subject_11_to_20_scidata.zip` | 1.95 GB | `e5444c70…` |
| `datasets_subject_21_to_30_scidata.zip` | 1.97 GB | `5ba656b6…` |

If figshare is unreachable, put the zips anywhere on disk and run
`python scripts/download_data.py --from-zip <zip> [<zip> ...]`.

## File layout

```
data/raw/mat/GDN0001/GDN0001_1_Resting.mat
                     GDN0001_2_Valsalva.mat
                     GDN0001_3_TiltUp.mat
                     GDN0001_4_TiltDown.mat
data/raw/mat/GDN0004/GDN0004_3_Apnea.mat      # the running number shifts when Apnea exists
...
```

Each file is a MATLAB **v5** MAT-file (readable with `scipy.io.loadmat`, no HDF5 needed) containing
one scenario of one subject.

**Subject IDs.** Use the folder name. `measurement_info` has two irregular IDs: `GND0006` (letters
swapped, inside `GDN0006/`) and `GDN0025_no02` (inside `GDN0025/`). `io.list_recordings` uses the
folder name.

## Fields

All 135 files have exactly the same fields, and the sampling rates are identical in every file.

| field | rate | dtype / shape | meaning | used for |
|---|---:|---|---|---|
| `radar_i`, `radar_q` | `fs_radar` = 2000 Hz | float64 (N,) | raw six-port I and Q baseband channels (arbitrary ADC units, DC offset of several hundred to thousands of units) | **input** |
| `tfm_ecg1`, `tfm_ecg2` | `fs_ecg` = 2000 Hz | float64 (N,) | two ECG leads (mV) | **HR reference** |
| `tfm_z0` | `fs_z0` = 100 Hz | float64 (N/20,) | thoracic impedance Z0 (Ω, 10–47 Ω); respiration modulates it | **BR reference** |
| `tfm_icg` | `fs_icg` = 1000 Hz | float64 (N/2,) | impedance cardiogram (dZ/dt) | unused |
| `tfm_bp` | `fs_bp` = 200 Hz | float64 (N/10,) | continuous non-invasive blood pressure (mmHg) | unused |
| `tfm_intervention` | `fs_intervention` = 2000 Hz | float64 (N,) | marker channel: ~3.45 V idle, ~0 V while the operator holds the marker button | **event labels** |
| `tfm_param` | per beat | struct (115 files) / empty (20 files) | TFM beat-to-beat parameters: `HR` (bpm), `RRI` (ms), `BR`, `SV`, `sBP`, `dBP`, … (33 fields) | HR cross-check |
| `tfm_param_time` | per beat | float64 (beats,) | timestamps (s) of `tfm_param` | HR cross-check |
| `measurement_info` | – | 3 strings | `[recording date-time, scenario, subject id]` | – |

All channels of one file start at the same instant and have the same duration, so
`len(radar_i)/2000 == len(tfm_z0)/100`.

`tfm_param` is empty for GDN0001–GDN0004 (all files), GDN0006 Valsalva/Apnea, and GDN0022 TiltUp.

### Missing values

The radar and the impedance channel never contain NaNs. The ECG has short NaN gaps (about 20 ms) in
GDN0009 Apnea, GDN0020 TiltUp, and GDN0028 TiltUp. **GDN0030 TiltUp has a 40 s ECG gap
(44.7–85.0 s)**. The HR reference is left undefined there, and those seconds are excluded from
scoring.

## Scenarios

| scenario | recordings | typical length | what happens | intervention marker |
|---|---:|---|---|---|
| **Resting** | 30 | 10 min (601–821 s) | lying still, spontaneous breathing | none |
| **Valsalva** | 27 | 16–22 min | three Valsalva manoeuvres (forced exhalation against a closed airway); markers ~20 s apart | 6 short pulses = start/end of 3 manoeuvres |
| **Apnea** | 24 | 1.5–7 min | two voluntary breath-holds | button held low for each breath-hold (13–87 s) |
| **TiltUp** | 27 | 10–13 min | tilt table raised from horizontal; recording continues while the subject is tilted | pulse pair (~16 s apart) brackets table movement |
| **TiltDown** | 27 | 7–13 min | tilt table lowered back to horizontal | pulse pair brackets table movement |

The marker conventions above were inferred from the data itself (pulse counts and spacing across all 135 files). For the exact clinical protocol, see the paper.
`io.parse_events` turns the marker channel into `(start, end)` intervals using these conventions.
Exceptions: 2 TiltUp and 3 TiltDown recordings have no markers. In 2 others of each, only one pulse
was logged, so no interval is formed. GDN0008 Apnea has a single, 68 s breath-hold.

### Recording durations (s)

| subject   |   Resting | Valsalva   | Apnea   | TiltUp   | TiltDown   |
|:----------|----------:|:-----------|:--------|:---------|:-----------|
| GDN0001   |       608 | 1001       | –       | 98       | 685        |
| GDN0002   |       622 | 993        | –       | 589      | 417        |
| GDN0003   |       601 | 1057       | –       | 769      | 643        |
| GDN0004   |       603 | 1088       | 147     | 698      | 664        |
| GDN0005   |       610 | 1083       | 151     | 448      | 605        |
| GDN0006   |       611 | 1310       | 144     | 796      | 666        |
| GDN0007   |       635 | 992        | 186     | 635      | 645        |
| GDN0008   |       619 | 988        | 107     | 707      | 660        |
| GDN0009   |       649 | 977        | 227     | 642      | 632        |
| GDN0010   |       639 | 992        | 265     | 643      | 638        |
| GDN0011   |       649 | 976        | 205     | 633      | 629        |
| GDN0012   |       648 | 980        | 402     | 636      | 635        |
| GDN0013   |       726 | 1009       | 109     | 661      | 643        |
| GDN0014   |       604 | 984        | 394     | 655      | 631        |
| GDN0015   |       648 | –          | –       | –        | –          |
| GDN0016   |       611 | 991        | 113     | 710      | 683        |
| GDN0017   |       603 | 1060       | 153     | 645      | 652        |
| GDN0018   |       636 | 1159       | 95      | –        | –          |
| GDN0019   |       603 | 1105       | 124     | 682      | 667        |
| GDN0020   |       640 | 987        | 247     | 718      | 599        |
| GDN0021   |       614 | 1067       | 105     | 760      | 637        |
| GDN0022   |       660 | 1095       | 154     | 650      | 678        |
| GDN0023   |       679 | 992        | 292     | 656      | 641        |
| GDN0024   |       610 | –          | –       | –        | –          |
| GDN0025   |       617 | 1028       | 342     | 648      | 641        |
| GDN0026   |       821 | –          | –       | 695      | 767        |
| GDN0027   |       628 | 1037       | 168     | 669      | 665        |
| GDN0028   |       612 | 993        | 242     | 636      | 637        |
| GDN0029   |       616 | 996        | 166     | 645      | 641        |
| GDN0030   |       627 | 1028       | 169     | 657      | 656        |

## Subjects

Per `additional_data.xlsx`: 14 male and 16 female subjects, age 30.7 ± 9.9 years (21–61), BMI
23.2 ± 3.3.

## Train/test split

`data/split.json` (seed 42, made by `python -m breathing_detection.split`): 24 training and 6 test
subjects, with no overlap (checked by `tests/test_split.py`).

* **test:** GDN0003, GDN0013, GDN0018, GDN0021, GDN0026, GDN0029. These give 25 recordings: 6 Resting,
  5 Valsalva, 4 Apnea, 5 TiltUp, 5 TiltDown.
* **train:** the other 24 subjects, which give 110 recordings.

## Derived signals (`data/processed/*.npz`)

`python -m breathing_detection.preprocess` writes one compressed `.npz` per recording. It contains:

| key | rate | meaning |
|---|---|---|
| `disp` | 50 Hz | chest displacement (mm) from causal arctangent demodulation (see `demod.py`) |
| `iq` | 50 Hz | calibrated (ellipse-corrected) I/Q, complex |
| `iq_resid` | 50 Hz | relative distance of each I/Q sample from the fitted circle (signal-quality feature) |
| `hr_ref`, `br_ref` | 1 Hz | reference HR (bpm) and BR (breaths/min) on a 1 s grid, NaN where undefined |
| `ecg`, `z0` | 100 Hz / 25 Hz | reference waveforms downsampled for the dashboard |
| `rpeaks`, `breaths` | – | detected R-peak and breath times (s) |
| `events` | – | `(start, end)` intervention intervals |
| `tfm_hr`, `tfm_hr_t` | per beat | TFM beat-to-beat HR, used to cross-check the ECG reference |

Exactly how the references are computed is described in `src/breathing_detection/reference.py`.

## Reference validation

Two independent checks (`data/processed/summary.csv`):

* **HR vs. the TFM's own beat-to-beat HR** (115 recordings that have `tfm_param`, both smoothed over
  8 s): median MAE **0.32 bpm**, 90th percentile 1.3 bpm, with the best agreement at zero lag (no time
  offset between the channels). The few larger differences come from two sources. In GDN0006 TiltUp,
  the TFM's HR has spikes up to 97 bpm while the RR series is regular (a TFM artefact). GDN0007 and
  GDN0009 have genuinely irregular rhythms (pauses and early beats), so implausible RR intervals are
  rejected there.
* **BR vs. the spectral peak of Z0** (centred 60 s windows): median MAE **0.98 brpm**, 90th
  percentile 2.8 brpm. The spectral check itself is coarse for irregular breathers.

Two pitfalls found and fixed while building the references:

1. **Cardiac ripples on Z0.** During long expiratory pauses, the ~1 Hz cardiac pulsation forms small
   local maxima. A median-prominence threshold counted them as breaths and doubled BR (≈20 instead of
   ≈10 brpm in GDN0028 and GDN0013). The fix is a threshold relative to the local breathing amplitude.
2. **Slow breathers.** GDN0003 and GDN0009 breathe at about 6 brpm with 10–14 s pauses, which the radar
   confirms. Only gaps > 20 s (or marked apnea/Valsalva intervals) count as breath-holds.

Fraction of seconds with an undefined reference (excluded from scoring for that rate):

| scenario | HR undefined | BR undefined |
|---|---:|---:|
| Resting | 1.9 % | 1.7 % |
| Valsalva | 1.5 % | 10.3 % (manoeuvres) |
| Apnea | 3.0 % | 57.6 % (breath-holds) |
| TiltUp | 0.9 % | 2.0 % |
| TiltDown | 2.3 % | 1.9 % |

## Radar calibration

The ellipse fit is accepted for 117 of 135 recordings; the other 18 fall back to a circle fit. The
**TiltDown** recordings showed why a single calibration is not enough. Moving the table changes the
static reflections, so the I/Q centre moves: with a fixed calibration from the first 20 s, the median
radial residual reached 2.8–9.6 (the circle no longer encloses the origin correctly). `demod.demodulate`
therefore re-calibrates causally. Every 10 s it checks the trailing 20 s, refits if the residual
exceeds 0.25, and keeps the phase continuous across the switch. The median residual over all
recordings is now 0.12.
