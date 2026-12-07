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

Exactly how the references are computed is described in `src/breathing_detection/reference.py`
and in the README.
