# Replication on Thunderbird block j = 20 (G7b)

This folder fixes the plan and the code of one out-of-sample check of the threshold analysis before any model scores the block: twelve trained models are run, with frozen weights and frozen thresholds, on the test split of Thunderbird block j = 20 (raw lines 200,000,001 to 210,000,000 of Thunderbird.log). No model is trained.

- PREREG_G7B.md: the plan (block, models, inference, primary and secondary tests, reporting).
- g7b_kinds.py, g7b_pins.py, g7b_infer.py, g7b_score.py: the label index, the pins, the inference driver and the scorer. They load frozen scripts of the study that are not in this repository; those scripts, the pins and the outputs go into the study's archive.
- g7b_pins.json: the SHA-256 of every data file, checkpoint, code file and reference output that the run reads.
- SHA256SUMS.txt: the SHA-256 of the files of this folder and of the block's label index and data files.
