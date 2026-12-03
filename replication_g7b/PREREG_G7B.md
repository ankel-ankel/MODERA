# Addendum G7b: replication of the threshold check on Thunderbird block j = 20

## Status of this file

- This file pre-registers one more out-of-sample (OOS) readout of the threshold check: the twelve models of the four j = 18 sets of PREREG_FRAMING.md (PF) G6/G7 are run, with frozen weights and frozen thresholds, on the test split of Thunderbird block j = 20, which no model has scored. No model is trained.
- It is frozen by a FREEZE_LOG.md entry headed "## Freeze G7b: <YYYY-MM-DD HH:MM>", which records the SHA-256 of this file and of every file listed under "Files". After the freeze, this file and those files are pushed to the public repository github.com/ankel-ankel/MODERA (folder replication_g7b). The commit hash enters PREREG_BATCH.md (PB) as the line `G7b pushed <commit> (PREREG_G7B).` below "## Deviations (append-only)". g7b_infer.py does not run block 20, and g7b_score.py does not score it, unless that line exists exactly once.
- Deviations from this file are logged in PB. This file is never edited after its freeze.

## Why this addendum

- On block j = 18 the threshold diagnosis could hardly have been contradicted, and the planned rule for a better threshold could not be met: only one of the twelve runs lost 0.02 or more of F1 at its validation threshold τ, and the rule asked for a median gain over every set. The midpoint threshold P-M removed most of the loss of that run, but this was described, not tested.
- This addendum tests P-M again on a new block with a criterion conditioned on the runs that lose F1 at τ, so that it can be met and can fail whatever the share of such runs, and it adds a test of the harm P-M does to the runs that do not lose.

## Known before this file

- All j = 18 results (G6 set outputs runs/framing/g6_j18_*.json, read and reported), and every earlier result of the study.
- The label scan of block j = 20 (revision/m3_thunderbird_blocks.jsonl, read before PF): 9,999,995 kept lines; 23,232 / 27 / 355 anomalous windows in training, validation and test.
- The block build and its label index (below). From the label index, read on 2026-12-03 at 13:18 (labels only): the 355 anomalous test windows form 70 episodes (longest 44 windows); categories as combinations: VAPI 327, SCSI 11, EXT_FS 5, CPU+VAPI 4, ECC 3, CPU 2, EXT_FS+MPT+SCSI 1, EXT_FS+SCSI 1; anomalous lines per window: 1 line 27, 2–10 lines 252, over 10 lines 76. Relative to the j = 16 training period that trained the models, 342 windows are of categories seen alone and 13 of a category absent from it.
- The smoke check of the driver on j = 18 (below).
- A replay check of g7b_score.py on j = 18 (a scratchpad script that put the j = 18 G7 units, attempt folders and label index in place of the block-20 ones and skipped the push and driver checks): the four G6 set outputs of j = 18 were reproduced with no difference in the per-run rows, the P-M and P-N rules, H-T1, the plateau band, the excluded and listed runs, the status or the mode. On j = 18 the primary label would read "transfers better" (one loss run, recovery share 0.82; P-M added more than 0.02 to none of the other 11 runs); P-0.5 and P-N would also read "transfers better", and P-low "does not transfer better". The constants below were set with these values known.
- No model has scored any split of block j = 20.

## Block

- Rule: PF "G7: block rule", unchanged: the usable block with the smallest j after the slices already used (j = 16 published, j = 17 Thunderbird_B1, j = 18 Thunderbird_B2). j = 19 is not usable (10 anomalous validation windows), so the block is j = 20 (raw lines 200,000,001–210,000,000).
- Build (2026-12-03, 13:14:19–13:15:43): the frozen revision/fresh_slice.py (SHA-256 0ea9fe2c…), mode build, dataset Thunderbird, offset 4, through revision/framing/g0a_low.py on CPU. It wrote data/Thunderbird_B4 (5 of 10,000,000 raw lines dropped; 69,999 / 10,000 / 20,000 windows; block_j 20). Its slice.json names the M3 rule for the reason PF gives for j = 18.
- Label index (13:16:53–13:18:02): revision/g7b/g7b_kinds.py, which loads the frozen revision/framing/window_kinds.py (SHA-256 ef885cf0…) and calls its functions unchanged. It adds the block's file names and window counts to two of its tables, builds the entry of Thunderbird_B4 with test kinds relative to the block's own training period and to the j = 16 training period (the computation window_kinds.py applies to Thunderbird_B2), and adds three checks: 9,999,995 kept lines; 23,232 / 27 / 355 anomalous windows; every anomalous test window seen alone relative to the block's training period. All 18 checks pass. Output runs/framing/g7_label_index_j20.json.
- Only the test split of block j = 20 is scored. No model scores its training or validation split.

## Models and thresholds

- The twelve models of the four j = 18 sets, each with the threshold and the validation scores that G6 used on j = 18: j18_E1T (b_e1t_s0, b_e1t_s12, b_e1t_s42; released code with patch P), j18_M1TB_M and j18_M1TB_C (m1_tb_M_s12, _s42, _s123 and m1_tb_C_s12, _s42, _s123; development code), j18_PUB (published checkpoint11, 31 and 32; their validation scores come from the G7 validation rescoring). The set members are resolved by the frozen G6 member functions (revision/framing_g7r, as on j = 18), so the E1-T members cut before j = 18 stay out.
- τ is each model's own threshold on the j = 16 validation split, as on j = 18. P-M, P-N, P-0.5 and P-low are the G6 policies (PF G6; g6_threshold.policy_thresholds): P-M is the logit midpoint between τ and the highest validation normal score below τ; P-N the lowest validation-normal score at or above which at most one tenth as many normal windows lie as there are anomalous validation windows; P-0.5 the threshold 0.5; P-low the lowest validation anomaly score.

## Inference

- revision/g7b/g7b_infer.py loads the frozen G7 driver revision/g0c/g7_infer.py (SHA-256 0c766ca9…) and g7_common.py (SHA-256 eb2ebc44…) and calls their functions unchanged: the pin, data, code-root, version and checkpoint checks, the gate, model loading, scoring, the unit checks and the attempt files. It replaces four things: the split table (one test unit, Thunderbird_B4, 20,000 windows, label index j20), the pins file (revision/g7b/g7b_pins.json, built by g7b_pins.py from the G7 pins file c0a61c0d… and the stage-2 E1-T pins, with the block's two data files and the j = 20 label index added), the output folder (runs/framing/g7b/<backend>/a<k>), and the run order (below).
- Gate: unchanged from G7 (rows 0–127 of each model's j = 16 test eval; tiers at 0.05 and 1.0; the D0 reference gated on BGL and given no unit). A model whose gate fails gets no unit and is listed.
- Order: one launch of backend rel (d0_ref, the three published models and the three E1-T models), then one of backend dev (the six M1 models). Each launch runs only when the GPU is idle, with no MODERA_ variable and no allocator setting. A backend with a complete attempt is never run again. An attempt that ends without done.json (an environment failure) may be launched again as a new attempt, and every relaunch is listed in PB. An attempt that stops on another exception ends G7b for that backend unless a bug of the classes PF G7 names is found; any correction is a new file whose hash enters PB.
- The driver prints paths and gate tiers only. No unit file or log is opened before g7b_score.py runs.

## Smoke check (before this file was frozen)

- g7b_infer.py in smoke mode scored the j = 18 test split (Thunderbird_B2) for pub_checkpoint11 (rel) and m1_tb_M_s12 (dev) into the scratchpad, after their gates, and the outputs were compared with the stored G7 units of j = 18. The rel launch ran an earlier version of g7b_infer.py that lacked only the push-line check of run mode and its record in start.json; the dev launch ran the frozen version. The result is recorded in the PB entry of this freeze. The smoke check read no output of block j = 20.

## Scoring

- revision/g7b/g7b_score.py loads the frozen G6 code of j = 18 (revision/framing_g7r: g6_threshold.py 5396bb77…, g6_inputs.py e0222708…, g0a_common.py a0556ef2…; it checks that the j = 18 set outputs name the same three hashes) and adds the window counts of Thunderbird_B4 (10,000 / 20,000) and its anomalous test count (355) to two of its tables. For each of the four sets it resolves the members as on j = 18, points each member's test unit to its G7b unit (each file checked against done.json), and runs the frozen G6 set function: τ replica checks, per-run policy rows with exact F1, best F1 and regret, the G6 per-set rule for P-M and P-N, H-T1 and the plateau band. A failed G6 check is final for that set, as in PF.
- Outputs, each created once and exclusively: runs/framing/g7b/g6_j20_E1T.json, g6_j20_M1TB_M.json, g6_j20_M1TB_C.json and g6_j20_PUB.json, in the format of the j = 18 G6 set outputs plus a field g7b (base set, hashes, pushed commit); and runs/framing/g7b/g7b_score.json with the primary and secondary verdicts and the descriptive counts. The script prints only paths and labels.
- Regret: ρ_r(t) = best F1 − F1 at t, both on the block-20 test split of run r, in exact arithmetic. Because the best threshold is chosen on the same split, ρ is an upper bound on what any rule could gain.

### Primary test (confirmatory): P-M against τ, pooled over the runs

- The unit is the run; each run is compared with itself, and no runs are paired.
- Loss runs L: runs with ρ_r(τ) ≥ 0.02. Other runs N: ρ_r(τ) < 0.02. Runs whose P-M is undefined are left out of both and listed.
- Recovery (V1): for r in L, s_r = (ρ_r(τ) − ρ_r(τ_M)) / ρ_r(τ). V1 = "recovers" if the median of s_r over L is at least 1/2, "does not recover" if it is below 1/2, and "not informative" if L holds no run with P-M defined. For an even count the median is the mean of the two middle values.
- Harm (V2): for r in N, h_r = ρ_r(τ_M) − ρ_r(τ). V2 = "harm" if more than one fifth of these runs have h_r > 0.02, "no harm" otherwise, and "not informative" if N holds fewer than 3 runs with P-M defined.
- Label: "transfers better on block 20" if V1 = "recovers" and V2 = "no harm"; "does not transfer better on block 20" if V1 = "does not recover" or V2 = "harm"; otherwise "recovery <V1>; harm <V2>".
- Constants: 0.02 is the G6 margin; 1/5 is the G6 outlier share; 1/2 states "most of the loss", the description given for the j = 18 run. They were set with the j = 18 per-run values known.
- What the account predicts and how the test can fail: the account (PF G6) puts τ at the lowest validation anomaly score, so a run loses when test anomalies score just below τ; P-M recovers such misses only when they lie between the highest validation normal score below τ and τ. The test fails if the misses of the loss runs lie lower, or if P-M adds false positives to the runs without loss.
- How likely an uninformative recovery part is: on j = 18 one run of twelve had ρ(τ) ≥ 0.02. If no run has it on j = 20, V1 is "not informative", and only V2 informs. This outcome is reported as such.

### Secondary readouts

- The same V1, V2 and label for P-0.5, P-N and P-low. P-0.5 and thresholds set from validation normals were found post hoc, on other logs, to help on some logs and hurt on others; block 20 is their first prospective test, and their labels are reported as secondary.
- Per set: the G6 per-set labels (P-M rule, P-N sensitivity, H-T1, plateau), with status OOS as on j = 18.
- Descriptive: per set, the number of runs with ρ(τ) ≥ 0.02 and ≥ 0.10; the run with the largest ρ(τ) on j = 18 and its ρ(τ) on j = 20.

## Reporting

- The primary label enters the abstract and the introduction of the paper whatever it is, with its counts (loss runs, recovery median, harm runs). A "not informative" recovery part is stated as such, without reading it as support or failure.
- Status words: the primary test is pre-specified and OOS (confirmatory); the G6 per-set labels on block 20 are OOS; the secondary policy labels are pre-specified but their rules were chosen after other logs were read, so they are reported as exploratory; the counts are descriptive.

## Files

- revision/PREREG_G7B.md (this file); revision/g7b/g7b_kinds.py; revision/g7b/g7b_pins.py; revision/g7b/g7b_pins.json; revision/g7b/g7b_infer.py; revision/g7b/g7b_score.py; runs/framing/g7_label_index_j20.json (hash only); data/Thunderbird_B4 test.csv and Thunderbird_B4_structured.csv (hashes in g7b_pins.json).
