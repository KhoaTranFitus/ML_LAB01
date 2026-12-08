# 3. Model design

## 3.1 Overall strategy

The assignment requires at least as many models as team members, i.e. five. Rather than trying models at random, each model tests **one hypothesis** drawn from the EDA. M2 is the full model and serves as the reference. Each of M3–M5 **differs from M2 in exactly one respect**, so any difference in results between M2 and that model can be attributed to that change.

```
              M1 (engine size only)
                     │  + remaining specifications
                     ▼
M3 (no cylinders) ◄── M2 (BASE) ──► M4 (log target)
                     │  + interaction
                     ▼
              M5 (engine size × segment)
```

All models are **Linear Regression fitted by ordinary least squares (OLS)** and share the following conventions, so their results are directly comparable:

- **Same data.** The same cleaned dataset and **one** shared 80/20 train/test split (3,382 / 846 rows, fixed random seed).
- **Same encoding.** Categorical features are one-hot encoded with reference levels `fuel_type = X`, `trans_type = A`, `vehicle_group = small_car`. Every design matrix was checked to have full rank, so all coefficients are identifiable.
- **Same metrics.** MAE, MSE, RMSE and R² on the test set, always in **L/100 km**. Mean RMSE is also computed with 5-fold cross-validation on the training set, and with group cross-validation in which all rows of the same make and model stay in the same fold, to check the effect of configurations repeated across years (section 2.5).

Notation: $y$ = `comb_l100`; $D_k$ is the dummy (0/1) for level $k$; $\mathcal{F}=\{Z,D,E\}$, $\mathcal{T}=\{AM,AS,AV,M\}$, $\mathcal{G}$ = the 6 segments other than `small_car`. The base feature set **BASE** is:

$$
\text{BASE}:\;\beta_0+\beta_1\,\text{engine}+\beta_2\,\text{cyl}+\beta_3\,\text{gears}+\beta_4\,\text{year}
+\sum_{f\in\mathcal{F}}\gamma_f D_f+\sum_{t\in\mathcal{T}}\delta_t D_t+\sum_{g\in\mathcal{G}}\theta_g D_g
$$

Each coefficient is the change in L/100 km when a feature increases by one unit (or when switching from the reference level to that level), **holding the other features constant**. This matches the situation of a buyer comparing two vehicles in the same segment that differ in only a few specifications.

## 3.2 M1 – Single-variable baseline

$$\hat y=\beta_0+\beta_1\,\text{engine\_size\_l}\qquad(2\text{ columns})$$

- **EDA evidence.** Engine size is the feature most correlated with the target (r = 0.806; exploratory R² 0.650), and the relationship is close to linear: a squared term raises R² by only 0.0062 (Figure 2.2).
- **Purpose.** Measures how much of the variation in consumption engine size explains on its own. M1 is the minimum benchmark: any more complex model must beat it to be worth using.
- **Expected limitation.** M1 ignores fuel type and segment, so it will be systematically wrong for groups that deviate from the common line. For example, E85 vehicles sit on average +4.10 L/100 km above it.

## 3.3 M2 – Full specification

$$\hat y=\text{BASE}\qquad(18\text{ columns})$$

- **EDA evidence.** At the same engine size, fuel type still shifts consumption from −0.75 (D) to +4.10 (E) (Figure 2.2). Segment medians differ by 3.9 L/100 km (Figure 2.4). CVTs have a clearly lower median (7.7 vs. 10.9–11.9) (Figure 2.6).
- **Hypothesis.** The specifications beyond engine size carry additional information, so M2 should have a clearly lower error than M1.
- **Purpose.** M2 uses every specification a buyer can know before buying, so it fits the application best. It is also the reference against which M3, M4 and M5 are compared.
- **Expected limitations.** Engine size and cylinders have VIF > 6, so their two coefficients are hard to separate, although predictions remain stable. 149 CVT vehicles have `gears = 0`, so the `gears` and AV coefficients must be read together. Diesel and E85 have few samples.

## 3.4 M3 – Without cylinders

$$\hat y=\text{BASE}-\beta_2\,\text{cylinders}\qquad(17\text{ columns})$$

- **EDA evidence.** r(engine size, cylinders) = 0.918; VIF 6.43 and 6.36 (Figures 2.8, 2.9).
- **Hypothesis.** Because cylinders are so strongly correlated with engine size, they add little information once engine size is known, so removing them should cost little accuracy.
- **Purpose.** If M3 performs close to M2, the simpler model is preferable and its coefficients are easier to read. If M3 is clearly worse, cylinders carry information of their own. Comparing M2 and M3 also shows how much the engine-size coefficient changes when cylinders are removed.
- **Expected limitations.** The engine-size coefficient absorbs the effect of cylinders. Accuracy may also drop, since one cylinder count spans many engine sizes.

## 3.5 M4 – Log target

$$\log y=\text{BASE}\qquad\Rightarrow\qquad\hat y=\exp(\widehat{\log y})\qquad(18\text{ columns})$$

- **EDA evidence.** The target is right-skewed (skewness 0.749), and the log brings it to −0.158 (Figure 2.1).
- **Hypothesis.** Specifications change consumption by a **percentage** (multiplicative effect) rather than by a **fixed amount** (additive effect), so modelling $\log y$ should fit better than modelling $y$.
- **Implementation.** The model is fitted on the log scale, and predictions are transformed back with $\exp$, so MAE, RMSE and R² are reported in L/100 km and are directly comparable with the other models.
- **Reading the coefficients.** A coefficient $\beta$ corresponds to a change of about $(e^{\beta}-1)\times100\%$ in consumption.
- **Expected limitations.** A more symmetric target does not guarantee better residuals, so the residual plot must be checked. Exponentiating a log-scale prediction approximates the median rather than the mean, so predictions may be slightly low.

## 3.6 M5 – Engine size × segment interaction

$$\hat y=\text{BASE}+\sum_{g\in\mathcal{G}}\varphi_g\,(\text{engine\_size\_l}\times D_g)\qquad(24\text{ columns})$$

The engine-size slope in segment $g$ is $\beta_1+\varphi_g$. For the reference segment `small_car`, the slope is $\beta_1$.

- **EDA evidence.** Fitted separately by segment, one extra litre adds 1.94 L/100 km for `small_car` but only 1.17 for `pickup` (Figure 2.10). The single common slope assumed by M2 may therefore be wrong.
- **Hypothesis.** The effect of engine size differs between segments even after controlling for the other specifications, so allowing a separate slope per segment should reduce the error compared with M2.
- **Purpose.** This is the model most directly tied to the problem. Buyers compare vehicles **within the same segment**, so what they need to know is how much a larger engine costs *in their segment*. M5 gives a separate figure for each segment instead of one average.
- **Implementation.** Six interaction columns are added to M2, one per segment other than `small_car`; each equals the engine size for vehicles in that segment and 0 otherwise.
- **Expected limitations.** The number of coefficients grows from 18 to 24, and the interaction columns are correlated with engine size. The `van` coefficient (69 vehicles) will be imprecise. The per-segment slopes from the EDA may shrink once the other variables are included.

## 3.7 Summary and alternatives not pursued

| Model | Formula | Columns | Compared with | Only difference | Evidence |
|---|---|---:|---|---|---|
| M1 | `comb_l100 ~ engine_size_l` | 2 | – | Baseline | Figure 2.2 |
| M2 | `comb_l100 ~ BASE` | 18 | M1 | Adds remaining specifications | Figures 2.2, 2.4, 2.6 |
| M3 | `comb_l100 ~ BASE − cylinders` | 17 | M2 | Drops cylinders | Figures 2.8, 2.9 |
| M4 | `log(comb_l100) ~ BASE` | 18 | M2 | Target transformation | Figure 2.1 |
| M5 | `comb_l100 ~ BASE + engine_size_l × vehicle_group` | 24 | M2 | Adds interaction | Figure 2.10 |

Two alternatives were considered but not built as separate models:

- **A squared engine-size term.** It raised R² by only 0.0062 in the EDA, not enough to justify a separate model.
- **Ridge / Lasso.** These could handle the multicollinearity in M5, but go beyond the requirement to use Linear Regression as the main method. They remain a possible extension.

The main model selected in section 4 is saved and used directly by the application in section 6: it takes the original specifications as input and returns consumption in L/100 km.
