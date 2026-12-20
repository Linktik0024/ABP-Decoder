# PAC and Polar follow-up protocol

## Questions and fixed decisions

The frozen-mask experiment tests the value of aligning a basis to the current channel draw. Both codes use one seven-code backbone and no adapters. Do not select branches or fusion rules by test performance. The primary two-branch comparison uses summed pre-head embeddings with one affine bias. Report the logit average as a sensitivity check. The random-priority control uses a fresh independent order for each frame and the true hard decisions. It matches the marginal basis law under continuous i.i.d. observations. This is a transfer test with tied weights, not a reproduction of the full trained FCrossED model.

The trajectory experiment isolates test-time refresh, given a T=4 checkpoint trained with refresh. Reuse recomputes the syndrome at every pass and holds the channel-selected basis fixed. The primary comparison is refresh versus reuse on 16,384 frames at 2.70 dB. Use the two-sided exact conditional McNemar test on the discordant counts. The shared weights do not answer which policy would win after separate training.

The first independent sample at 2.70 dB compares SF2 with branchwise OSD-1 to OSD-3. Four independent groups of 16,384 all-zero frames are fixed. Keep this sample and its exact two-sided McNemar result separate from the new grid and the exploratory sweep. Results for the other decoders are descriptive.

## Independent threshold grid

The earlier sweep had only two bracketing points 0.5 dB apart for PAC. The fixed point comparison cannot measure the size of a threshold shift. For a separate grid use fresh random valid PAC(128,64) words, independent at each SNR. Use the same zero-shot checkpoint, T=4, S1=64, W2=16, no second pass on the pair branches, BF16 autocast, batch 1024. Never train, change settings or select a checkpoint on these frames.

- Eb/N0 = 2.50, 2.60, 2.70, 2.80, 2.90, 3.00 dB, each with 4 independent groups of 32,768 frames, 786,432 frames in total. No error-based stopping or post-hoc extension.
- Primary estimand is the SF2+Branch-OSD-1 threshold minus the OSD-3 threshold at codeword FER = 0.001. A negative value favors the hybrid. All other comparisons are descriptive. Report pure neural separately. Use the same group and frame for all decoders within an SNR.
- Use an observed hit or the first downward crossing between adjacent positive FERs, linear in log10(FER). Do not extrapolate. Keep this grid separate from the earlier sweeps.
- Form a paired percentile interval from 20,000 multinomial bootstrap draws of the joint frame-failure pattern counts within each independent SNR and seed group. Recompute both thresholds per draw, subtract within the draw, and use quantiles 0.025 and 0.975. RNG is NumPy default_rng(640270). Report the fraction of bracketed draws. If less than 99% of draws are bracketed, report the missing fraction and suppress the interval. Treat the interval as conditional on this checkpoint, tested code, finite grid, interpolation and noise model. It does not measure training variation or interpolation bias.
- Include codeword BER, FER, trigger frequencies and neural passes in the archive. Summarize paired counts at 2.70 dB. For descriptive per-point plots use 95% Wilson intervals, with no simultaneous coverage claim.
- No additional experiments are implied by this document.
