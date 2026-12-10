---
title: "Machine learning for the weir discharge coefficient with honest intervals: open tilting-weir data and a lesson from an under-documented thesis data set"
author: "R. O. Adaramodu"
date: "December 2026, draft"
---

## Abstract

Machine-learning models for the weir discharge coefficient $C_d$ are usually judged on random splits of the data they were trained on, and they rarely come with an interval. I refit $C_d$ for 440 published runs over sharp-crested plates tilted from 25.7° to 90° in two flumes (Pugh et al. 2023, 2024). The candidates are a Gaussian process (GP), gradient boosting with CV+ prediction intervals, the Kindsvater-Carter relation and a least-squares refit of the same linear form with an angle term. On random 5-fold splits the GP predicts discharge with a mean absolute percentage error (MAPE) of 0.53% and 93% coverage of its 95% intervals, against 1.50% for the linear refit. When a whole weir configuration is held out, the ranking flips. The linear refit has a MAPE of 1.64% with 90% coverage, while the GP (2.45%, 68% coverage) and boosting (1.81%, 65%) give intervals that are far too narrow. Moving from one flume to the other makes this worse: as low as 39% coverage for the GP. Repeat set-ups run on different days differ by about 0.01 in $C_d$. That is about the size of the held-out error, so the limit is systematic set-up to set-up variation, not model flexibility. The second part reanalyses ten runs from my B.Eng. thesis over a semicircular broad-crested weir. The crest height was not recorded and depths were read from the bed. As a result $C_d$ can be anything from 0.03 to 1.0 depending on the assumed crest height, and no model can fix that. I close with what a repeat study would need to record.

## 1 Introduction

Sharp-crested and tilting weirs are still the cheapest way to measure flow in canals and laboratory flumes, and everything rests on the discharge coefficient $C_d$. For a vertical, full-width thin-plate weir the Kindsvater-Carter relation (Kindsvater and Carter 1959) gives $C_d$ as a linear function of $H/P$. It is the basis of the USBR Water Measurement Manual method (USBR 2001) and of ISO 1438 (ISO 2017). Once the plate is tilted, or the crest is curved or of finite length, those relations stop applying directly and each geometry needs its own calibration (Chanson and Montes 1998; Azimi and Rajaratnam 2009; Pugh et al. 2024).

That calibration gap is where machine learning has been tried. Recent studies fit tree ensembles, support vector machines or neural networks to $C_d$ and report coefficients of determination near 0.98 (e.g. Dhar et al. 2025). Two things are often missing. First, models are tested on random splits of the same experiments they were trained on, which says little about a new installation. Second, they give a single $C_d$ with no interval. For a measuring structure the interval matters more than the third decimal of the estimate.

This note does two things. The main part refits $C_d$ for an open data set of tilting weirs (Pugh et al. 2023, 2024). It uses a GP, which gives a predictive distribution directly, and gradient boosting wrapped in CV+ intervals (Barber et al. 2021). Both are compared with Kindsvater-Carter and with a least-squares refit, under three splitting schemes of increasing difficulty. The second part goes back to my own thesis data (Adaramodu 2024), on which I first planned this refit. It shows why those ten runs can't support one.

## 2 Data

### 2.1 Tilting weir data set

Pugh et al. (2023) published 440 head-discharge readings from the experiments behind Pugh et al. (2024), under a CC0 licence. A sharp-edged plate hinged at the bed was set at angles $\theta$ from 25.7° to 90° from the horizontal bed. Eleven set-ups (codes A to K) were run at Colorado State University (EFML) with a 0.3 m crest and four (L to O) at INRAE Lyon (HHLab) with a 1.0 m crest. The head $h$ was measured 0.8 m upstream, relative to the crest, with a stated accuracy of ±0.001 m. Discharge is stated to ±0.0003 m³/s. Heads run from 18 to 139 mm, discharges from 1.4 to 84 L/s and $H/P$ from 0.20 to 1.08.

Three features of the data matter later. First, each flume used a single plate, so $P = L_p \sin\theta$ ($L_p$ = 0.150 m at EFML, 0.126 m at HHLab), and $H/P$ and $\theta$ are partly confounded. Second, set-ups D/E (45°) and F/G (50°) repeat the same geometry on different days. Third, the file gives crest length but not channel width. The paper describes a 0.3 m and a 1 m flume, which match the two crest lengths, so I treat all weirs as full width ($b = B$). That is an assumption. Water temperature is not reported. I assume 20 °C, which only enters through the Reynolds number.

### 2.2 Thesis data set

The thesis tested one semicircular broad-crested model spanning a 0.300 m flume at Landmark University, in free flow. Ten discharges were set by opening the supply valve in steps. The upstream depth $y_0$ and downstream depth $y_d$ were read at single points, from the channel bed. Discharge $Q_a$ was measured volumetrically by timing the drain-down after the bench gate was closed. The crest height, crest radius and crest length were not recorded. Neither were the head over the crest, the bed slope, the gauge type and its accuracy, or the water temperature. Measured discharges were 0.13 to 0.20 L/s, in a flume rated for 30 L/s. The thesis reported $C_d = Q_a / (1.705\, b H^{3/2})$ with a mean of 0.023. That is one to two orders of magnitude below published values for curved crests, and the thesis already flagged it as suspect.

## 3 Methods

**Discharge coefficient.** For the tilting weirs $C_d$ is defined through the rectangular weir equation with the Kindsvater-Carter effective head,

$$Q = C_d \, \tfrac{2}{3} \sqrt{2g}\; b \,(h + k_h)^{3/2}, \qquad k_h = 0.003\ \text{ft} = 0.91\ \text{mm},$$

so every model predicts the same quantity. The width correction $k_b$ is set to zero. USBR (2001) gives it only as a graph, and for a full-width weir it is a small fraction of $b$. That is an assumption, and it would scale $C_d$ by a constant without changing any comparison. All errors are scored on $Q$, after converting the predicted $C_d$ back through the same equation.

**Baselines.** The published baseline is Kindsvater-Carter for $L/B = 1$, $C_e = 3.220 + 0.4000\, h/p$ in ft$^{1/2}$/s (USBR 2001, Table 7-1). Dividing by $\tfrac23\sqrt{2g}$ gives $C_d = 0.602 + 0.075\, H/P$. It is meant for vertical plates, so applying it to tilted plates shows the cost of ignoring the tilt. The refit baseline keeps the linear form and adds the angle, $C_d = a + c\,H/P + d\cos\theta$, fitted by ordinary least squares with the usual $t$-based 95% prediction interval.

**Gaussian process.** The GP (Rasmussen and Williams 2006) takes three dimensionless inputs: $H/P$, $\theta$ and $\log_{10} Re_H$ with $Re_H = \sqrt{gH}\,H/\nu$. $Re_H$ stands in for the viscous and surface-tension scale effects that Pugh et al. (2024) relate to the Reynolds and Weber numbers. In one fluid both depend only on $H$, so one is enough. Inputs and $C_d$ are standardised. The kernel is a constant times an anisotropic squared exponential plus white noise, with hyperparameters fitted by maximising the marginal likelihood (two optimiser restarts). The 95% interval is the predictive mean ± 1.96 standard deviations, noise included.

**Gradient boosting with CV+.** The tabular model is histogram gradient boosting (Friedman 2001; scikit-learn, Pedregosa et al. 2011) on the same inputs: depth 3, learning rate 0.05, 300 trees, at least 10 samples per leaf. The settings were chosen once and not tuned on the test folds. The training set is split into 10 folds, and each fold's model predicts its held-out points. The interval for a new point is formed from the quantiles of the fold models' predictions, plus and minus each training point's held-out residual. This is the CV+ interval of Barber et al. (2021). Its coverage guarantee (at least $1-2\alpha$) assumes the test point is exchangeable with the training data, and that is exactly what fails when a new configuration is held out.

**Validation.** There are three schemes:

1. Repeated random 5-fold (two repeats), which mostly tests interpolation within known set-ups.
2. Leave-one-configuration-out, where a configuration is facility plus angle, so D/E and F/G each form one group (13 groups).
3. Facility transfer: train on EFML and predict HHLab, and the reverse.

I report the RMSE of $C_d$, the RMSE, MAPE and mean signed bias of $Q$, and the coverage and mean width of the nominal 95% intervals.

**Noise floor and repeats.** Reading the stated accuracies as bounds of uniform errors, $u = a/\sqrt3$, one reading carries a relative standard uncertainty in $C_d$ of $\sqrt{(u_Q/Q)^2 + (1.5\,u_h/H_e)^2}$ (JCGM 2008a). As an empirical check, a quadratic in $H/P$ is fitted to one set-up of each repeat pair and scored on the other.

**Thesis sensitivity.** With $P$ unknown, $C_d = Q_a/(1.705\,b\,(y_0-P)^{3/2})$ is only defined for an assumed $P$. I scan $P$ from 40 to 95 mm and find the single $P$ that lets one constant $C_d$ fit all ten runs best. I then propagate assumed reading errors by Monte Carlo (JCGM 2008b): uniform ±0.5 or ±1 mm on $y_0$ and ±5% on $Q_a$, with 20 000 draws. The critical depth $y_c = (q^2/g)^{1/3}$ from the measured unit discharge gives an independent check. In free flow over a broad crest the head should be about $1.5\,y_c$.

## 4 Results

### 4.1 Tilting weirs

Figure 1 shows the data. The plates at 25.7° to 53° pass 5 to 10% more flow than a vertical plate at the same $H/P$. The 64° to 90° plates sit close to each other and below the Kindsvater-Carter line. Even for the vertical plates alone, Kindsvater-Carter overpredicts $Q$ by 3.2% (EFML, 27 runs) and 2.2% (HHLab, 22 runs) on average. Over all angles it underpredicts by 3.6% with a MAPE of 4.4% (Table 1). The least-squares refit on all 440 runs is

$$C_d = 0.562 + 0.113\,H/P + 0.068\cos\theta, \qquad s = 0.0125.$$

![Figure 1. Measured $C_d$ against $H/P$, coloured by plate angle. Circles are the 0.3 m EFML flume and triangles the 1 m HHLab flume. The dashed line is Kindsvater-Carter for a vertical full-width plate.](figures/fig1_data_overview.png){width=75%}

Table 1. Out-of-sample scores. Kindsvater-Carter has no fitted parameters, so its scores are the same under every scheme that tests all runs.

| Scheme | Model | RMSE $C_d$ | RMSE $Q$ (L/s) | MAPE $Q$ (%) | Bias $Q$ (%) | 95% PI coverage (%) | PI width (% of $Q$) |
|---|---|---|---|---|---|---|---|
| Random 5-fold ×2 | Kindsvater-Carter | 0.034 | 1.00 | 4.40 | −3.59 | – | – |
| | Linear refit | 0.013 | 0.32 | 1.50 | 0.04 | 94.8 | 7.3 |
| | Gaussian process | 0.005 | 0.16 | 0.53 | 0.00 | 93.2 | 2.7 |
| | Boosting + CV+ | 0.006 | 0.18 | 0.67 | 0.04 | 96.3 | 3.9 |
| Leave config out | Linear refit | 0.014 | 0.34 | 1.64 | 0.06 | 89.5 | 7.3 |
| | Gaussian process | 0.020 | 0.71 | 2.45 | 0.26 | 67.7 | 9.9 |
| | Boosting + CV+ | 0.016 | 0.61 | 1.81 | 0.19 | 65.0 | 3.8 |
| EFML → HHLab | Kindsvater-Carter | 0.030 | 1.62 | 3.94 | −2.95 | – | – |
| | Linear refit | 0.011 | 0.44 | 1.31 | 0.48 | 97.2 | 7.7 |
| | Gaussian process | 0.023 | 1.43 | 2.62 | −2.43 | 39.3 | 4.2 |
| | Boosting + CV+ | 0.019 | 1.03 | 2.12 | −0.69 | 52.3 | 3.1 |
| HHLab → EFML | Kindsvater-Carter | 0.036 | 0.70 | 4.55 | −3.80 | – | – |
| | Linear refit | 0.014 | 0.30 | 1.74 | −0.61 | 82.0 | 5.6 |
| | Gaussian process | 0.016 | 0.29 | 1.89 | 0.05 | 85.3 | 6.2 |
| | Boosting + CV+ | 0.018 | 0.39 | 2.23 | −0.23 | 68.8 | 5.7 |

On random splits both ML models are three times more accurate than the linear refit. Their intervals are well calibrated and a third to a half as wide (Table 1). That is the result most ML studies would report. Holding out whole configurations changes the picture. The linear refit barely moves (MAPE 1.50 to 1.64%), while the GP's MAPE rises almost fivefold to 2.45% and boosting's to 1.81%. Both ML models now cover only 65 to 68% of held-out runs with their nominal 95% intervals. Training in one flume and predicting the other is harder still for the ML models. The GP trained on EFML underpredicts HHLab by 2.4% on average and covers 39% of it. The linear refit transfers with a 1.31% MAPE and 97% coverage.

![Figure 2. Error in predicted discharge against head when each configuration is held out. Errors come in bands, one per held-out configuration, rather than as scatter around zero.](figures/fig2_error_vs_head.png){width=100%}

Figure 2 shows why. Held-out errors are not random scatter. Each configuration sits on its own band, offset by a roughly constant percentage across its whole head range. The ML models fit the training configurations to within the measurement scatter. They then carry that confidence over to a configuration whose offset they have never seen. Figure 4 breaks the scores down per configuration. Most of the damage comes from two set-ups in the 53-64° range, EFML 64° and HHLab 59°, where the GP and boosting both miss by about 5% with coverage between 0 and 39%. For EFML 64° the linear refit also misses, by 3.4%. The data has too few angles in that range to tell whether $C_d$ changes abruptly there or the two set-ups are simply off.

![Figure 3. GP mean and 95% band for four EFML angles, fitted to all data, with the measured points. Bands widen where the data stop, e.g. below $H/P$ = 0.4 at 25.7°.](figures/fig3_gp_curves.png){width=75%}

The GP fitted to all data (Fig. 3) has a standardised length scale of 0.25 for $\theta$, against 2.5 for $H/P$ and 1.8 for $\log Re_H$. It treats the angle as the input that changes $C_d$ fastest, so it has little to go on between tested angles. Its fitted noise corresponds to a $C_d$ standard deviation of 0.004. That is well below the 0.014 (EFML) and 0.010 (HHLab) median that the stated instrument accuracies imply (2.1% and 1.5% of $C_d$). The stated accuracies are therefore conservative bounds, or mostly systematic within a set-up, rather than random reading noise. The repeat set-ups point the same way. A curve fitted to D predicts E with a mean offset of 0.010 in $C_d$ (about 1.5% in $Q$), and F predicts G with an offset of 0.003. The between-day offset is comparable to the leave-configuration-out RMSE of the best model (0.014).

![Figure 4. Coverage of nominal 95% intervals (top) and MAPE (bottom) for each held-out configuration.](figures/fig4_coverage_by_config.png){width=100%}

### 4.2 Thesis data

Figure 5 and Table 2 summarise the thesis runs. Allowing one constant $C_d$ for all ten runs, the best-fitting crest height is $P$ = 70.5 mm with $C_d$ = 0.060 and a coefficient of variation of 4.4%. That is still sixteen times below a typical curved-crest value near 1. To reach $C_d$ ≈ 1 the head has to shrink to a few millimetres, and then the answer becomes very sensitive to depth reading error. At $P$ = 92 mm the heads are 4 to 12 mm and $C_d$ ranges from 0.28 to 1.01 across the runs, and a ±1 mm reading error alone gives a median 95% band 34% wide. The critical-depth check gives the same conclusion from another direction. The measured unit discharges imply $y_c$ = 2.7 to 3.6 mm, and hence heads of 4.0 to 5.3 mm. With those heads, $y_0 - 1.5y_c$ would put the crest at 92.0 mm in run 1 and 98.7 mm in run 10, which is impossible for one fixed weir. Either $Q_a$ is too low, which is plausible for a drain-down volume on a bench sized for much larger flows, or the bed-referenced depths are off by several millimetres, or both. The reported thesis $C_d$ values (crosses in Fig. 5) correspond to none of these consistent readings.

Table 2. Thesis $C_d$ for assumed crest heights. Band width is the median width of the Monte Carlo 95% band relative to the median, with ±5% on $Q_a$.

| Assumed $P$ (mm) | Head range (mm) | Mean $C_d$ | $C_d$ range | 95% band, ±0.5 mm (%) | 95% band, ±1 mm (%) |
|---|---|---|---|---|---|
| 50 | 46–54 | 0.027 | 0.025–0.031 | 10.5 | 12.4 |
| 70 | 26–34 | 0.058 | 0.055–0.062 | 11.7 | 15.1 |
| 80 | 16–24 | 0.107 | 0.098–0.127 | 13.2 | 18.7 |
| 85 | 11–19 | 0.166 | 0.140–0.222 | 14.8 | 22.2 |
| 90 | 6–14 | 0.321 | 0.221–0.551 | 18.0 | 29.1 |
| 92 | 4–12 | 0.484 | 0.278–1.012 | 20.2 | 34.1 |

![Figure 5. Thesis runs. Left: $C_d$ for three assumed crest heights with Monte Carlo 95% bands (±1 mm on $y_0$, ±5% on $Q_a$), and the values reported in the thesis. Right: misfit of a single constant $C_d$ against assumed $P$.](figures/fig5_thesis_sensitivity.png){width=100%}

## 5 Discussion

The headline numbers in Table 1 depend entirely on how the data are split. On a random split a GP or boosted model looks three times better than a two-parameter refit and gives tight, well-calibrated intervals. Those intervals describe repeat readings at a configuration the model has already seen. They do not describe a new installation, where the error is dominated by a set-up offset of 1 to 5% that none of the inputs explains. The repeat pairs D/E and F/G show the same offset with nothing changed but the day. I would read any ML study of $C_d$ that reports only random-split scores as an upper bound on what a new structure will achieve.

The second lesson is about where the intervals come from. CV+ is valid only if training and test runs are exchangeable. The GP's interval assumes the fitted kernel is right. Both assumptions break together when a configuration is held out, and the intervals don't widen to compensate. The OLS interval of the linear refit is crude, but its single residual variance pools the between-configuration offsets. That is why it happens to be roughly right (82 to 97% coverage across the three hard schemes). A practical fix for the ML models would be to calibrate the interval on grouped rather than random folds, so that the residuals used for CV+ include the set-up offset. Another would be a hierarchical model with a random offset per configuration. I haven't tested either here.

For practice, the simple refit $C_d = 0.562 + 0.113\,H/P + 0.068\cos\theta$ predicts held-out tilting weirs in these two flumes to within about 2% MAPE, with a ±3.6% band. That is the level one could reasonably claim for a new installation of the same design without site calibration. Pugh et al. (2024) propose a physically based head correction for the tilt. I could not access its coefficients, so I did not compare against it directly. That comparison is the obvious next step.

The thesis data teach the more basic point. A $C_d$ is only as good as the head datum and the discharge it is built on. Without the crest height, the head is unknown. With a head of a few millimetres, a 1 mm reading error moves $C_d$ by 20 to 30%. And with a drain-down discharge measured on a bench sized for flows a hundred times larger, the absolute level of $Q$ is uncertain too. ML on the ten runs would have fitted the reported numbers very well and meant nothing. A repeat study should record the crest geometry ($P$, radius, crest length). It should measure the head relative to the crest with a point gauge at least four times the maximum head upstream (USBR 2001). It should measure $Q$ independently, with a calibrated weir or a flow meter, and over a range closer to the flume's capacity. Each condition should be repeated on a separate day, so that set-up offsets can be estimated rather than discovered later.

## 6 Limitations

The tilting weir results come from 15 set-ups in two flumes and 12 distinct angles (9 in the 0.3 m flume), with crest height tied to angle. The models cannot separate the effect of $H/P$ from that of $\theta$ beyond the tested combinations, and nothing here should be extrapolated to other plate lengths or approach conditions. Channel width, water temperature and the Kindsvater-Carter width correction are assumed, not measured. Five rows in the data are exact duplicates. I kept them, which makes the random split slightly optimistic. Model settings were fixed once and not tuned. A tuned GP or boosting model might do somewhat better on random splits, but tuning would not address the set-up offsets that dominate the held-out error. Only one random-split repetition count (5-fold ×2) was run because of compute limits at the time. The stated instrument accuracies were read as uniform bounds, and the evidence above suggests they are conservative. For the thesis, every number depends on assumed $P$ and assumed reading errors. The sensitivity analysis shows the spread, but it cannot recover the true $C_d$.

## 7 Conclusions

On open tilting-weir data, a GP and gradient boosting predict discharge to about 0.5% within known set-ups but 1.8 to 2.5% on a held-out configuration. Their nominal 95% intervals cover between 39 and 85% of runs from an unseen configuration or flume, and less than 70% in five of the six cases. A least-squares refit of the classical linear form with a $\cos\theta$ term does as well or better on new configurations (1.3 to 1.7% MAPE), and its intervals stay near nominal. The limiting factor is set-up to set-up offset, about 1.5% between repeats, not the flexibility of the model. ML studies of weir coefficients should report grouped or cross-facility validation and calibrate intervals on it. The thesis data cannot give a defensible $C_d$ because the head datum and crest height were not recorded. The measurement protocol in Section 5 is what a repeat study needs.

## Data and code

Tilting weir data: Pugh et al. (2023), CC0. Code, cleaned data and every table and figure: https://github.com/ranmdy/weir-discharge-ml (`src/run_all.py`, `src/thesis_case.py`).

## References

Adaramodu, R. O. (2024). *Experimental investigation of flow characteristics over semicircular broad-crested weir models.* B.Eng. thesis, Department of Civil Engineering, Ekiti State University, Nigeria.

Azimi, A. H., and Rajaratnam, N. (2009). Discharge characteristics of weirs of finite crest length. *Journal of Hydraulic Engineering*, 135(12), 1081–1085.

Barber, R. F., Candès, E. J., Ramdas, A., and Tibshirani, R. J. (2021). Predictive inference with the jackknife+. *Annals of Statistics*, 49(1), 486–507. https://doi.org/10.1214/20-AOS1965

Chanson, H., and Montes, J. S. (1998). Overflow characteristics of circular weirs: effects of inflow conditions. *Journal of Irrigation and Drainage Engineering*, 124(3), 152–162.

Dhar, M., Sapkota, S. C., Saha, P., and Arora, S. (2025). Evaluating discharge coefficient of rectangular sharp crested weirs using machine learning models. *Water Resources Management*, 39(8), 4151–4171. https://doi.org/10.1007/s11269-025-04152-3

Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

ISO (2017). *ISO 1438:2017 Hydrometry — Open channel flow measurement using thin-plate weirs.* International Organization for Standardization, Geneva.

JCGM (2008a). *JCGM 100:2008 Evaluation of measurement data — Guide to the expression of uncertainty in measurement.* Joint Committee for Guides in Metrology. https://doi.org/10.59161/JCGM100-2008E

JCGM (2008b). *JCGM 101:2008 Evaluation of measurement data — Supplement 1 to the GUM: Propagation of distributions using a Monte Carlo method.* Joint Committee for Guides in Metrology.

Kindsvater, C. E., and Carter, R. W. (1959). Discharge characteristics of rectangular thin-plate weirs. *Transactions of the American Society of Civil Engineers*, 124, 772–801. https://doi.org/10.1061/TACEAT.0007696

Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Pugh, J. E., Venayagamoorthy, S. K., Gates, T. K., Berni, C., and Rastello, M. (2023). *Data for: A novel and enhanced calibration of the tilting weir as a flow measurement structure.* Dryad. https://doi.org/10.5061/dryad.xksn02vn4

Pugh, J. E., Venayagamoorthy, S. K., Gates, T. K., Berni, C., and Rastello, M. (2024). A novel and enhanced calibration of the tilting weir as a flow measurement structure. *Journal of Hydraulic Engineering*, 150(2), 04023064. https://doi.org/10.1061/JHEND8.HYENG-13796

Rasmussen, C. E., and Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning.* MIT Press, Cambridge, MA.

USBR (2001). *Water Measurement Manual*, 3rd ed., revised reprint. U.S. Department of the Interior, Bureau of Reclamation, Denver, CO.
