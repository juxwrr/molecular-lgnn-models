# Results section: analyses and figure plan

Plan for the Results figures of the angle-aware LGNN paper. Figure 1 (architecture) already exists, so Results figures start at Figure 2. Nothing here has been built yet.

## 1. What good Results sections do

Sources: Hazra & Hazra (JEI 2022), Maheshwari & Gupta (JEI), Santhosh and Mak (IJHSR 2026), Cranmer et al. 2020 (LNN), Bhattoo et al. 2023 (LGNN), Sanchez-Gonzalez et al. 2020 (GNS), Fu et al. 2022 ("Forces are not enough").

| Pattern | Seen in | Use here |
|---|---|---|
| Restate the hypothesis, then give the headline numbers in a table | Hazra (Table 1 RMSE/MAPE, then "as we hypothesized") | Table 2 opens Results; the text says whether the 0.90 cosine target was met |
| Show the whole error distribution, not just the mean | Hazra (% error scatter over every molecule), Mak (predicted vs reference parity) | Force parity plots and per-window error distributions |
| Find where the model fails and explain it physically | Hazra (worst molecules share 3+ fluorine atoms) | Per-atom and per-element force error; worst test windows |
| Plot error against time, not just at one horizon | Bhattoo (rollout error and energy violation vs time, 95% CI band), GNS (rollout MSE vs time) | Rollout RMSE for steps 1 to 100 |
| One short-time panel and one long-time panel | Cranmer Fig. 2 (dynamics agree early, energy conservation differs late) | K = 16 and K = 100 shown together |
| Force accuracy does not guarantee good simulation; check structural observables | Fu et al. (stability, h(r) interatomic-distance distribution) | Optional bond-length and h(r) check on long rollouts |
| Show every seed, state the spread | Maheshwari (SEM in tables), Bhattoo (CI bands), Fu (SD over 5 runs) | Each seed is a dot; bands are min to max across seeds |
| Ablations isolate each design choice | GNS (bar per ablation), Bhattoo (data efficiency) | known_t and noise_1e-3 variants |

Things to avoid: the GNS supplement shows only CConv's best seed (biased), and Hazra's scatter plots have no reference line or summary statistic on the plot.

## 2. Data available

All local, no new training needed.

| Source | Contents | Runs |
|---|---|---|
| `runs/local_study/{ethanol,aspirin}/main/M{1,2,3,6}_s{0-4}` | `evaluation.json` (K16/K100 RMSE, force cosine/MAE, learned masses, energy R²), `metrics.jsonl` (loss every update, validation every 1,000), `best.npz` weights | 5 seeds × 4 models × 2 molecules |
| `runs/local_study/aspirin/known_t`, `noise_1e-3` | Same files | M1/M3 known_t (3 seeds); M1/M2/M3 noise (3 seeds) |
| `runs/md22_oci/md22/M{2,3}_s{0-2}`, `md22_oracle_m6`, `md22_kaggle/.../M6_s1` | Ac-Ala3-NHMe evaluations and weights | 3 seeds M2/M3; 2 seeds M6 |
| `~/Downloads/md17_ethanol.npz`, `md17_aspirin_dl/md17_aspirin.npz`, `runs/md22_kaggle/output_v8/md22_Ac-Ala3-NHMe.npz` | Reference trajectories, DFT forces and energies | — |

`evaluation.json` keeps only scalars. Error-vs-time curves, force parity data and per-atom errors need a **regeneration pass**: reload `best.npz` and replay the same 500 test windows (seed 3079, as in `evaluate()`). Weights are not changed. JAX is only installed in WSL (`~/training/gpu-venv7`, JAX 0.10.0, matplotlib 3.11.2), so this pass runs there.

**One finding already in the data.** The angle-aware LGNN recovers the true atomic masses without being given them. With carbon fixed at 12.011, it learns H ≈ 0.97–1.04, O ≈ 15.8–16.5 and N ≈ 13.9–14.0 amu (true: 1.008, 15.999, 14.007). The decoupled LNN learns H = 1.5–7.9 and O = 12–28. Figure 6 shows this.

## 3. Figures and tables

Labels: **E** = existing files, **R** = needs the regeneration pass. "Seeds" means 5 seeds for MD17 and 3 for MD22.

### Table 2: Main results (E)
- **Rows:** M1, M2, M3, M6 for each of the three molecules.
- **Columns:** K16 RMSE (Å), K100 RMSE (Å), force cosine, force MAE (kcal mol⁻¹ Å⁻¹), completed runs out of total.
- **Values:** mean ± SD over seeds. M1 shows "failed (0/5)".
- **Formatting:** same as Table 1.

### Figure 2: Rollout error vs prediction horizon (R)
- **Main result figure.** Three panels: A) ethanol, B) aspirin, C) Ac-Ala3-NHMe.
- **Axes:** x is steps 1–100; y is position RMSE (Å) on a log scale.
- **Plotted:** one line per model (M2, M3, M6) as the mean over seeds, with a min-to-max band across seeds. The ballistic baseline (constant velocity) is a dashed grey line.
- **Markers:** vertical dotted lines at K = 16 (the training horizon) and K = 100.
- **Claim:** M3's error grows slowest. M6 is competitive up to K = 16 but diverges beyond the horizon it was trained on.
- **Check:** values at steps 16 and 100 must match `evaluation.json` to within 1e-6. This also validates the regeneration pass.

### Figure 3: Seed-level spread (E)
- **Layout:** dot plots, 2 rows × 3 molecules.
- **Panels:** A–C) K100 RMSE; D–F) force cosine.
- **Plotted:** each seed is a dot (jittered); a horizontal bar marks the mean. A dashed line marks the 0.90 cosine target.
- **Claim:** M3 is consistent across seeds (K100 spread < 0.03 Å). The GNS varies by 2× across seeds on ethanol (0.96–2.16 Å).

### Figure 4: Force parity (R)
- **Layout:** 2 × 3 hexbin panels.
- **Axes:** DFT force component vs predicted component (kcal mol⁻¹ Å⁻¹) on equal axes, with a y = x line. Cosine and MAE are printed in each panel.
- **Panels:** A–C) M3 on each molecule; D–F) M6 on each molecule. M2 goes to Supplementary Figure S1.
- **Claim:** M3 reproduces DFT forces it was never trained on. GNS accelerations, converted to forces with the true masses, scatter widely.

### Figure 5: Where the force error sits (R)
- **Layout:** Hazra-style failure analysis. A) aspirin; B) Ac-Ala3-NHMe.
- **Plotted:** per-atom force cosine for M3, as bars ordered by atom index and coloured by element (H, C, N, O). A small 2D structure inset numbers the atoms.
- **Text:** the worst atoms are named, for example methyl or hydroxyl hydrogens.
- **Optional extra panel:** force cosine against the atom's number of bonded neighbours.
- **Claim:** to be written after seeing the data. Do not assume which atoms are worst.

### Figure 6: Learned atomic masses (E)
- **Plotted:** learned mass / true mass for H, N and O; M2 vs M3 for each molecule.
- **Axes:** log y. A solid line at 1 marks the true mass; carbon is fixed at 1 by the gauge, so it is not plotted.
- **Points:** each seed is a dot.
- **Claim:** M3's mass blocks are physical. Its learned H and O masses are within 4% of the true values on all three molecules (from the numbers in section 2). M2's are off by up to 8×.

### Figure 7: Training dynamics (E)
- **Layout:** aspirin only. Ethanol goes to the supplement.
- **Panel A:** normalised loss vs update for M1–M3 and M6, smoothed with a 200-update rolling median. The curriculum stages (K = 1, 2, 4, 8, 16) are alternating grey bands, and each M1 run's termination point is marked with ×.
- **Panel B:** validation K16 RMSE every 1,000 updates, mean ± range over seeds.
- **Claim:** M1 stalls and fails before 10,000 updates. M3 keeps improving through each curriculum stage.

### Figure 8: Ablations (E)
- **Layout:** paired dot plot for aspirin: main vs known_t vs noise_1e-3, for M1, M2 and M3.
- **Panels:** A) K100 RMSE; B) force cosine.
- **Claim:** giving M1 the true kinetic energy lets it train, but it reaches only cosine 0.24 (vs 0.94). The angle-aware structure, not kinetic-energy learning, explains the gap. M3 is unchanged by 10⁻³ Å input noise.

### Figure 9: Example trajectory (R)
- **Layout:** one aspirin test window.
- **Panel A:** a backbone bond length vs time over 100 steps: DFT in black, M3, M6.
- **Panel B:** a bond angle vs time.
- **Panel C:** atom positions at step 100 overlaid (DFT vs M3) in a 2D projection.
- **Choice of window:** pick it by rule, for example the median-error window, not the best one, and say so in the caption.

### Supplementary (optional, adds compute)
- **S1:** M2 force parity.
- **S2:** ethanol training curves.
- **S3:** learned potential energy vs DFT energy (offset R² from `evaluation.json` is only 0.18–0.69, so report it honestly).
- **S4:** structural stability. Following Fu et al., run 1,000-step rollouts from 20 windows and compare h(r) (interatomic distance histograms, M3 vs M6 vs DFT). Report time to first bond-length deviation > 0.5 Å.
  - This is a new experiment, so Methods would need a sentence added. Skip it if you want Results to use only the runs already described.

That gives 8 main figures, 1 table and up to 4 supplementary figures.

## 4. Formatting, matched to Figure 1 and JEI

- **Font:** serif with Computer Modern maths (`font.family = serif`, `mathtext.fontset = cm`), so axis labels match Figure 1's CodeCogs LaTeX. Sizes: 9 pt labels, 8 pt ticks, 9 pt bold panel letters.
- **Panel letters:** bold capital **A**, **B**, **C** at the top-left outside the axes. JEI captions refer to them as "A)", "B)".
- **Size:** full width 6.5 in (the 468 pt text width), single panel 3.2 in. Export 300 dpi PNG for the Google Doc, plus PDF.
- **Axes:** black lines 0.6 pt, ticks pointing in, no top or right spines, no gridlines except a light one on log-scale panels.
- **Model encoding:** fixed everywhere, using the colour-blind-safe Okabe–Ito palette, and readable in greyscale.

  | Model | Colour | Line | Marker |
  |---|---|---|---|
  | M3 angle-aware LGNN | vermillion #D55E00 | solid | ● |
  | M6 GNS | blue #0072B2 | dashed | ■ |
  | M2 decoupled LNN | green #009E73 | dash-dot | ▲ |
  | M1 plain LNN | purple #CC79A7 | dotted | × |
  | DFT reference | black | solid | — |
  | Ballistic baseline | grey #999999 | dashed | — |

- **Units:** in the axis label in parentheses, e.g. "Position RMSE (Å)".
- **Captions:** JEI style, 10 pt, below the figure, as in the current Figure 1. "**Figure N: One-sentence finding.** A) … B) … Lines show the mean over five seeds; bands show the range." Each caption names the claim, so it is stated three times: once in the Results text, once in the figure, once in the caption.

## 5. Build plan

```
paper_figs/
  style.py        rcParams, MODEL_STYLE table, panel_label(), save(fig, name)
  collect.py      Windows Python: evaluation.json + metrics.jsonl -> figdata/*.csv
  regen.py        WSL venv: best.npz -> figdata/rollout_<sys>_<run>.npz
  fig02_rollout.py ... fig09_trajectory.py   one script per figure, read figdata only
  make_all.py     runs every figure script; writes figures/*.png and *.pdf
```

1. **style.py and collect.py.** Build the E figures first (Table 2, Figures 3, 6, 7, 8). They need no JAX and take minutes.
2. **regen.py.** Import `molecular_lgnn` and reuse `load_positions`, `bounds`, `random_starts(seed 3079)`, `windows`, `MolecularModel.rollout` and the force/gauge code from `evaluate()`.
   - Save per-step positions error (500 × 100), per-atom predicted and true forces, and one full trajectory.
   - Time one run first, then run the rest in the background. There are 37 completed runs to replay (M1 failures are skipped).
3. **Verify the regeneration.** K16/K100 RMSE and cosine from regen must equal `evaluation.json`. If they don't, stop and find out why before plotting.
4. **Build the R figures** (2, 4, 5, 9).
5. **Review every figure at final size:**
   - It reads in greyscale.
   - Labels are at least 8 pt.
   - Each number in the text matches the figure.
   - The worst-case and example windows were chosen by a stated rule.
6. **Into the doc.** Draft Results text and captions. Images from local files can't be inserted by URL through the Docs API, so either you insert them (Insert → Image → Upload from computer) or I upload them to Drive and insert from there.

Open choices for you: whether to include Supplementary S4 (new long-rollout experiment), and whether Figure 9 should use aspirin or Ac-Ala3-NHMe.
