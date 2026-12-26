# Tool wear prediction from milling sensor data

**Self-study project.** A small, complete machine learning workflow on a public
dataset, done to build and demonstrate basic familiarity with ML for process
monitoring. All code is in the two notebooks in this repository. The code was written with AI assistance. All analysis decisions are
documented and explained in this README.

## 1. Aim

Predict the flank wear VB of a face milling tool from acoustic emission (AE),
vibration and spindle current signals, and test honestly whether the sensor
signals add information beyond the known process parameters.

The main questions were:

1. How well can simple models predict VB for a tool they have never seen?
2. Do sensor features predict better than cutting time and cutting conditions alone?
3. Does a small neural network help on such a small dataset?

## 2. Data

NASA Milling Data Set (Agogino and Goebel, NASA Prognostics Data Repository,
file "3. Milling.zip"). The data is not included in this repository. Download it
and place `mill.mat` in the `data` folder.

- 16 cases, 167 runs in total. Each case is one set of 6 inserts on a 70 mm face mill.
- 8 combinations of depth of cut (0.75 or 1.5 mm), feed (0.25 or 0.5 mm/rev) and
  material (cast iron or steel). Each combination was run twice, with a new set of inserts.
- Spindle speed 826 rev/min (nominal 13.8 Hz). With 6 inserts, the nominal tooth
  passing frequency is about 83 Hz.
- Six signals per run: AC and DC spindle motor current, vibration at table and
  spindle, AE at table and spindle. 9000 samples at 250 Hz, so 36 s per run.
- The AE and vibration signals were filtered and passed through an RMS meter
  (time constant 8 ms) before sampling. They are energy envelopes, not raw
  signals. Raw AE (50 kHz and above) is not in the dataset.
- VB was measured with a microscope on some runs only.
- All six signals were recorded by one acquisition system at the same rate,
  so they are already time-synchronised.

![Measured wear curves](figures/wear_curves.png)

## 3. Data inspection and cleaning

| Step | Runs removed | Runs left |
|---|---|---|
| All runs | | 167 |
| VB not measured (includes one run with 15360 samples) | 21 | 146 |
| Non-physical values in all channels (case 2, run 1) | 1 | 145 |
| Dead AE_table sensor (case 6 run 1, case 7 run 4, case 8 run 3) | 3 | **142** |

Case 6 had only one run, so 15 cases remain.

Further decisions:

- **smcDC was excluded from the features.** It reaches the acquisition limit in
  about 40 runs, mostly high-wear runs, where the current is highest. Its
  features would saturate exactly where wear is largest. It was still used to
  see the cutting phases.
- **Analysis window: 18 s to 27 s (samples 4500 to 6750).** Each run contains
  air, tool entry, steady cutting and, at feed 0.5, tool exit. During entry the
  signal level depends on how far the cutter has engaged, and the entry time
  varies between runs. The window covers steady cutting with full engagement
  in all runs.
- The window and the frequency bands were chosen from the signals and from
  process physics only. VB was not used for these choices.

![Raw signals of one run](figures/raw_signals.png)
![Analysis window](figures/window.png)

## 4. Features

Features were computed per run, inside the window. The raw signals were not used
as model inputs: 11,250 values per run against 142 runs would invite
overfitting, and features do not depend on when an event occurs in the window.

**AE_table, AE_spindle, vib_table, vib_spindle (8 features each):**

- mean, RMS, standard deviation, peak
- log kurtosis: the logarithm of the ordinary kurtosis. A few runs contain
  isolated spikes that gave kurtosis values up to about 450. The cause (glitch
  or real event) could not be determined, so the runs were kept and the
  logarithm was used to compress the scale.
- three relative band energies. The mean was removed, a Hann window applied and
  the FFT taken. The energy in each band was divided by the total energy
  (excluding 0 Hz). Fractions describe the shape of the spectrum. Absolute
  energies would mostly repeat the standard deviation (Parseval).

| Band | Range | Physical meaning |
|---|---|---|
| spindle | 12 to 15 Hz | once per revolution, unequal inserts |
| harm2to5 | 25 to 70 Hz | 2nd to 5th spindle harmonics |
| tooth | 77 to 85 Hz | tooth passing, 6 insert engagements per revolution |

The average spectra show clear peaks at about 13.5 Hz and its harmonics, with a
strong 6th harmonic near 81 Hz. Because the AE and vibration channels are RMS
envelopes, these are envelope spectra: they show how the signal energy
fluctuates, not the acoustic frequency content.

**smcAC (3 features):** RMS, peak and log kurtosis. Its mean is close to zero
(AC signal) and its spectrum is dominated by the motor's electrical frequency.

In total: **35 sensor features**.

![Average spectra](figures/spectra.png)

## 5. Models and validation

**Inputs**

- Reference: time, depth of cut, feed, material. No sensors.
- Sensor: the 35 sensor features only.
- Combined: both.

**Models**

- Mean only (predicts the average training VB), as a sanity check.
- Linear regression, with standardised features.
- Random forest, 500 trees, scikit-learn defaults otherwise.
- MLP: one hidden layer of 16 ReLU neurons, L2 penalty alpha = 0.01,
  max_iter = 3000, standardised features. Trained with 5 random seeds.

**Validation: leave-one-case-out.** Each fold trains on 14 cases and predicts
all runs of the held-out case. This is repeated for all 15 cases. Runs of one
case share one tool and lie on one wear curve. With a random split, a test run
would have its neighbours from the same tool in the training data, and the
error would look too good. Holding out whole cases tests the real question:
can the model estimate the wear of a new tool?

Standardisation is fitted inside each fold, on the training cases only.
All model settings were fixed before seeing results and were not tuned.

Metrics: MAE and RMSE in mm, computed over all out-of-fold predictions.
For reference, the mean VB is 0.343 mm and the range is 0 to 1.53 mm.

## 6. Results

### 6.1 Main results (leave-one-case-out)

| Model | Inputs | MAE (mm) | RMSE (mm) |
|---|---|---|---|
| Mean only | none | 0.201 | 0.265 |
| Linear regression | reference | 0.130 | 0.195 |
| **Random forest** | **reference** | **0.080** | **0.130** |
| MLP (5 seeds) | reference | 0.161 (0.151 to 0.171) | 0.246 |
| Linear regression | sensor | 0.226 | 0.316 |
| Random forest | sensor | 0.141 | 0.213 |
| MLP (5 seeds) | sensor | 0.361 (0.274 to 0.472) | 0.513 |
| Random forest | combined | 0.133 | 0.207 |

- The best model uses process information only.
- The sensor random forest is clearly better than the mean, so the sensor
  features carry wear information, but less than time and conditions here.
- Adding the sensor features to the process features made the random forest
  worse (0.133 vs 0.080 mm). A likely reason is that the sensor features also
  vary between tools and setups for reasons unrelated to wear, and with 14
  training tools the model fits these patterns.
- Linear regression on 35 correlated sensor features is worse than predicting
  the mean.

### 6.2 Effect of leakage

The same sensor random forest, evaluated with a random 5-fold split instead of
leave-one-case-out, gives an MAE of 0.103 mm instead of 0.141 mm. A random split
would have overstated the performance by about a quarter.

### 6.3 Predicted vs measured VB

![Predicted vs measured](figures/pred_vs_measured.png)

All models underpredict the highest wear values. Case 13 reaches 1.53 mm, while
no other case exceeds 1.14 mm. A random forest predicts averages of training
values, so it cannot predict above the training range. The sensor models flatten
at about 0.4 to 0.6 mm.

### 6.4 Feature importance (sensor random forest)

![Feature importance](figures/feature_importance.png)

| Channel | Summed importance |
|---|---|
| vib_spindle | 0.362 |
| AE_spindle | 0.222 |
| AE_table | 0.168 |
| smcAC | 0.149 |
| vib_table | 0.100 |

The two AE channels together account for 0.39. The top features are
vib_spindle_mean (0.186), AE_spindle_band_tooth (0.122), vib_spindle_rms (0.098)
and smcAC_rms (0.092). The tooth passing band of the AE envelope ranks high in
both AE channels.

These values come from one random forest trained on all 142 runs, using the
built-in impurity importance. They describe what a model with an MAE of
0.141 mm relies on. They do not show that these features measure wear.
Correlated features share importance, and impurity importance is biased
towards continuous features. Permutation importance would be more robust.

### 6.5 Neural network

![Random forest vs MLP](figures/rf_vs_mlp.png)

| Model | Training MAE (mm) | Leave-one-case-out MAE (mm) |
|---|---|---|
| Random forest, reference | 0.027 | 0.080 |
| Random forest, sensor | 0.038 | 0.141 |
| MLP, reference (seed 0) | 0.125 | 0.161 |
| MLP, sensor (seed 0) | 0.124 | 0.344 |

- The MLP was the weakest model on both feature sets.
- Its error varied strongly with the random seed (0.27 to 0.47 mm on sensor features).
- It made physically impossible negative predictions: 31 of 142 on sensor
  features, 6 on reference features. The random forests made none.
- It underfitted the training data. For seed 0 on reference features, training
  stopped after 162 of 3000 iterations, because the loss improvement fell below
  scikit-learn's default tolerance (0.0001). The target was not scaled.

With 142 runs from 15 tools, a network with 593 parameters is a poor match. The
random forest was the safer choice on this small tabular dataset.

### 6.6 Sensor-group comparison

The same three models, with identical settings and the same
leave-one-tool-out validation, were trained on six input groups. Only the
input group changes. The current group contains smcAC only, because smcDC
was excluded for clipping (section 3).

| Input group | Features | LR | RF | MLP (5 seeds) |
|---|---|---|---|---|
| AE only | 16 | 0.151 | 0.151 | 0.241 |
| Vibration only | 16 | 0.232 | 0.164 | 0.324 |
| Current only (smcAC) | 3 | 0.159 | 0.182 | 0.184 |
| All sensors | 35 | 0.226 | 0.141 | 0.361 |
| Process only | 4 | 0.130 | **0.080** | 0.161 |
| All sensors + process | 39 | 0.206 | 0.133 | 0.373 |

Pooled MAE in mm. Mean-only baseline: 0.201 mm. Per-fold results are in
`03_sensor_groups.ipynb`.

![Error by input group](figures/sensor_groups.png)

Before running, the following rule was fixed: sensor fusion is counted as
supported if, for the random forest, all sensors give a lower pooled MAE
than the best single sensor group and are better in at least 10 of the 15
folds. The best single group was chosen after seeing its test error, which
favours the single sensor, so the test is conservative towards fusion.

**Does fusing all sensors beat the best single sensor?**
For the random forest, yes, slightly: 0.141 mm against 0.151 mm for AE
alone, better in 11 of 15 folds (mean fold difference 0.018 mm). The gain
is small and not statistically conclusive (a one-sided sign test gives
p of about 0.06). For linear regression and the MLP, fusion was worse
(better in 4 and 0 of 15 folds). With 142 runs, only the random forest
coped with the larger, correlated feature set. Whether fusion helps
depended on the model as much as on the sensors.

**Does adding sensors to the process parameters help?**
No. For all three models, adding sensor features to the process parameters
increased the error. For the random forest, it helped in 1 of 15 folds only.

**Does this agree with the feature importance in section 6.4?**
Only partly. Summed importance ranks vibration first (0.46, against 0.39
for AE and 0.15 for current), but AE alone gives the lowest error of the
single groups. Importance shows which features a model used to fit its
training data, not which features transfer to a new tool. Correlated
features also share or take over each other's importance, and impurity
importance is biased towards continuous features. The difference between
AE alone and vibration alone (0.151 against 0.164 mm) is also small, so
the ranking of single groups is uncertain.

## 7. Discussion

In this dataset, cutting time and conditions predict tool wear better than the
sensor features, and sensors did not improve on them. This is plausible: the
experiment is highly controlled, with 8 fixed conditions repeated twice, so
wear is quite predictable from time. Every held-out case also has a twin with
the same conditions in the training data. A direct comparison of sensor groups (section 6.6) gave the same picture:
fusing all sensors helped the random forest slightly, but no sensor group
came close to the process parameters.

This does not show that sensors are of little value in general. Sensor
monitoring is most useful when the process varies in ways that are not known in
advance, such as a weaker tool, a harder material batch or chipping. The dataset
documentation itself notes that tool life varies considerably under seemingly
identical settings. This dataset contains too few tools to test that properly.

The most transferable lessons were practical: inspect the data before modelling
(corrupted runs, a clipped channel, a dead sensor), compute features from the
steady part of the process, validate by tool rather than by run, and compare
against simple baselines.

## 8. Limitations

- **Small dataset:** 142 runs from 15 tools. Every result carries large uncertainty.
- **Milling, not other processes.** Results do not transfer directly to other
  processes such as polishing.
- **Offline analysis only.** No real-time implementation.
- **Pre-processed signals.** AE and vibration are RMS envelopes sampled at
  250 Hz. Raw AE was not available.
- **VB definition unclear.** The documentation does not state whether VB is the
  value of one insert, the mean or the maximum over the six inserts.
- **Time unit assumed** to be minutes; the documentation does not state it.
- **No tuning.** Model settings were fixed in advance. A tuned model, using
  nested grouped cross-validation, might perform better. The random forest
  used scikit-learn's default of considering all features at each split.
- **MLP training** stopped early on the default tolerance and the target was not scaled.
- **Fixed window** of 9 s; entry and exit phases, which may also carry wear
  information, were not used.
- **Feature importance** is impurity-based and computed on the training data.
- **Simple feature-level fusion only.** Features from all sensors were
  concatenated. The signals were already synchronised and sampled at one
  rate, so the harder parts of real multi-sensor fusion (time alignment,
  different sampling rates, calibration, missing sensors) were not
  addressed. Decision-level fusion was not tested.
- **Many comparisons.** Six groups and three models give 18 results from
  15 tools. Small differences between them should not be over-interpreted.

## 9. Repository structure and how to run

```
01_explore.ipynb    loading, inspection, cleaning, feature extraction
02_models.ipynb     models, validation, results, figures
03_sensor_groups.ipynb  sensor-group comparison (section 6.6)
figures/            all figures in this README
requirements.txt    package versions
data/               place mill.mat here (not included)
```

Tested with Python 3.12 on Windows, CPU only.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run `01_explore.ipynb` first. It writes `data/features.csv`, which
`02_models.ipynb` reads.

## 10. Reference

A. Agogino and K. Goebel (2007). Milling Data Set. BEST Lab, UC Berkeley.
NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
