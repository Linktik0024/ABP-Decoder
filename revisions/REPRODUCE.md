# Reproducing the fixed PAC and Polar experiments

The paper is in `paper/main.pdf`. The primary estimate compares SF2 with branchwise order-1 ordered statistics decoding to channel OSD-3 on PAC(128,64). The target is codeword FER = 0.001. Lower required Eb/N0 is better. See Appendix D and `revisions/paired_protocol.md` for the sampling and analysis decisions.

## Rebuild from the archived observations

Run the following in the directory containing `src/`, `results/` and `paper/`. Plotting and analysis use Python 3.12, NumPy 2.3.3 and Matplotlib 3.10.8. These commands do not load the neural models. They write derived files in the extracted copy. The four raw experiment JSON files remain unchanged.

```sh
python -m src.analyze_pac_grid
python -m src.summarize_controls
python -m src.summarize_exploratory
python -m src.plot_pac_grid
python -m src.make_paper_figures
(cd paper && tectonic --keep-logs main.tex)
```

The local build used Tectonic 0.17.0 with XeTeX and BibTeX. Install the Liberation Serif, Sans and Mono families for the manuscript. The plotting code uses DejaVu and STIX fonts. TeX can download dependencies on its first run. With all packages cached, add the Tectonic flag `-C` to build offline. To compile the separate LaTeX source archive, change into its directory containing `main.tex` and run only the Tectonic command. It already contains the vector figures and generated table rows.

The grid script prints the primary estimate. The archived results give 2.722201 dB for the hybrid, 2.788148 dB for OSD-3 and a difference of −0.065947 dB. The 95% paired percentile interval is [−0.121462, −0.029217] dB. All 20,000 resamples bracket both crossings. The pure SF2 estimate is 2.858093 dB. The SF2 hybrid remains 0.161678 dB above OSD-4. Only 96.13% of OSD-4 draws cross within the grid, below the 99% rule for publishing that interval.

### Data and figure map

| Manuscript location | Inputs in results/ | Rebuilt files |
|---|---|---|
| Figure 2, Tables 8 and 16 | pac_grid.json | pac_grid_analysis.json, pac_grid_*.csv, fig5_pac_grid.pdf |
| Tables 2 and 13–15 | mask_controls.json, basis_refresh.json, pac_replication.json | fixed_controls.csv and four LaTeX fragments |
| Table 1 and Figure 4 | Three track1_*sf2.json files and paper_gap_benchmarks.json | exploratory_curves.csv, exploratory_rows.tex, fig2_main_fer.pdf |
| Figures 1, 3 and 5 | Architecture definition and the original results listed in Table 9 | fig1_architecture.pdf, fig4_ldpc_scaling.pdf, fig3_transfer_ablation.pdf |

The other historical tables are typeset in the LaTeX source. Table 9 identifies their input records. The supplemental copy of `results/paper_gap_benchmarks.log` is an excerpt containing only the adapted BCH bit-mismatch result. The original run did not log the corresponding LLR deviation. The source archive excludes local build intermediates. The data archive removes machine paths, device indices, host-specific GPU inventories and UUIDs from copies of JSON metadata. Numerical observations, settings, seed keys and decoder order are retained.

### Reading the grid

The grid contains 24 groups of 32,768 frames. Four groups at each of six SNRs give 131,072 observations per point. Each frame is evaluated by all eight decoders. Group-level histograms use failure bit i for decoder i in `protocol.decoder_order`, counting from the least significant bit. Bin zero counts observations decoded correctly by all methods. Each joint histogram carries the full information needed for paired FER inference. The archive stores aggregate counts. It omits received vectors and individual bit positions.

- `pac_grid_curves.csv` gives frame and full-codeword bit errors. Each BER denominator is 128 times the frame count. Wilson intervals are pointwise for FER.
- `pac_grid_pairs.csv` uses the order in the first and second columns of decoder names. A win for the first decoder appears in `first_correct_second_wrong`.
- `pac_grid_thresholds.csv` gives absolute thresholds and within-resample differences. A blank threshold means the positive measurements did not bracket the target. A blank interval means fewer than 99% of draws bracketed the estimand. Only `sf2_o1_vs_osd3` is primary. Uncertainty is conditional on the frozen checkpoint, code, BI-AWGN channel and chosen interpolation.
- `pac_grid_sensitivity.csv` reports post hoc interpolation on the probability scale and four leave-one-replication-out summaries. The subsets overlap. They do not provide training-seed uncertainty.
- `pac_grid_work.csv` gives neural passes and pre-pruning upper bounds on branch OSD calls and test error patterns. Those budgets do not count actual visits or measure latency.
- `fixed_controls.csv` contains per-seed rows and pooled rows labeled `all`. Use one level of aggregation. The separate all-zero 2.70 dB replication gives 75 versus 93 errors and a two-sided exact McNemar p-value of 0.0854. Keep this sample separate from the random-codeword grid.
- `exploratory_curves.csv` reconstructs integer error counts by rounding stored FER times the recorded frame count. The earlier runs used outcome-dependent stopping and do not enter the primary analysis. Historical `osd4_mld_fer` keys refer to finite-order OSD-4. A stopping flag such as `ml_cert_rate` can include exits based on search bounds.

## Optional decoder replay with the supplied weights

The original fixed studies used Linux x86-64, an NVIDIA GeForce RTX 4090, Python 3.12.13, PyTorch 2.9.1+cu128, CUDA 12.8, NumPy 2.3.3 and SciPy 1.16.3. Replays require a BF16-capable NVIDIA GPU and a C++ compiler with OpenMP. Compile on the target machine. Run the four commands sequentially with a fresh output directory. Use the same output directory for all four studies. Existing archived results stay in `results/`.

```sh
g++ -O3 -march=native -fopenmp -shared -fPIC cpp/abp_osd.cpp -o cpp/libabp_osd.so
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
python -m src.eval_mask_controls --output-dir replay
python -m src.eval_basis_refresh --output-dir replay
python -m src.eval_pac_replication --output-dir replay
python -m src.eval_pac_grid --output-dir replay
python -m src.analyze_pac_grid --input replay/pac_grid.json --out replay
python -m src.summarize_controls --input replay --out replay --paper replay/paper
python -m src.plot_pac_grid --input replay/pac_grid_analysis.json --paper replay/paper --preview replay/grid.png
```

The evaluators query physical devices, select an eligible GPU by UUID, and take a shared lock. An optional `--gpu` takes a physical index. The helper limits the current user to three active physical devices and requires visibility into the NVIDIA inventory. The mask and refresh controls each write one file and refuse to overwrite it. For a partial single-point replication, repeat its command with `--resume`. The grid resumes at the next complete group boundary when the same command is repeated. Device and library differences can affect individual floating-point decisions.

The mask study uses `foundation_fcrossmpt_7codes.pt` with FP32 arithmetic. PAC is held out and Polar is seen. The systematic row supports in `data/polar_128_64_basis.json` are those recorded in the mask experiment. They let the evaluator reconstruct the checks when the [CrossMPT code database](https://github.com/iil-postech/crossmpt/blob/main/Codes_DB/POLAR_N128_K64.txt) is absent. The other three experiments use `fcrossmpt_eBCH_128_64_sys.pt` and `abp_ecct_eBCH_128_64_T4_r8_damped_hm50.pt` in BF16 autocast. The PAC generator and noise model are in `src/bch_codes.py` and `src/ppv_bounds.py`.

## Main model training recipe

The following commands document the eBCH training path. They use a separate output tree and are unnecessary for evaluation with the supplied weights. The archived training histories in `p0_1_*.json` and `p0_2_*.json` include the arguments and validation results. For each adapter we saved the checkpoint with the lowest final-step validation FER. The archived backbone, anchored adapter and damped adapter were selected at steps 16,000, 6,000 and 4,375 respectively. The grid uses only the supplied frozen models. No second training seed was used to estimate the reported confidence interval.

```sh
python -m src.train_static_fcrossmpt --code 'eBCH(128,64)' --steps 20000 --seed 42 --output-root retrain
python -m src.train_abp_ecct --backbone_ckpt retrain/checkpoints/fcrossmpt_eBCH_128_64_sys.pt \
    --T_train 3 --film_hidden 4 --steps 8000 --snr_min 1.5 --seed 42 --output-root retrain
python -m src.train_abp_ecct --backbone_ckpt retrain/checkpoints/fcrossmpt_eBCH_128_64_sys.pt \
    --init_plugin_ckpt retrain/checkpoints/abp_ecct_eBCH_128_64_T3_r8.pt \
    --T_train 4 --film_hidden 4 --steps 5000 --lr 0.0006 --snr_min 1.5 --snr_max 4.0 \
    --update_mode damped_ema --hard_mine_frac 0.5 --seed 43 --tag damped_hm50 --output-root retrain
```

This supplement provides the frozen seven-code backbone for the mask control. It does not retrain that backbone, reproduce the published authors' own weights, or rerun the older sparse LDPC, latency and cross-backbone experiments. Their recorded results are included to trace the manuscript. The training recipe and portable GPU entry points have not been rerun as a new training or inference study after packaging.
