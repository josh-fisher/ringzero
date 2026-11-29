# T95: the data run as it was staged

The pipeline of docs/research/TOOLDS2.md ran in stages, because the GPU host throttled (about 24 generated
tokens/s for the whole job) and the jobs are capped at one hour. In order (S = the work folder):

1. `gen.py seeds S --eval-per-class 40` (EVAL seeds 1019 and the first TRAIN seeds), then
   `prompts.py rewrite S rw_in.jsonl`; GPU job A1 ran the 1019 EVAL rewrite prompts (the job was stopped once they
   were done; its TRAIN rows were not used).
2. The phrase-list split of TRAIN (gen.py `C`) and TRAIN-only leads for long_noisy were added, then
   `gen.py seeds S --only train --train-per-class 700` (TRAIN seeds 14,729; EVAL seeds unchanged, same checksum);
   `prompts.py rewrite S rw_in.jsonl --only train --train-seeds 900 --noq 120`; GPU job A2 (1020 prompts: 120 no-tool
   question prompts, 900 TRAIN rewrites).
3. `gen.py seeds S --classes multi_turn,mixed_lang,power,correction --eval-per-class 45 --seed 99` (148 extra EVAL
   seeds, ids x..., used as rule seeds); TRAIN extra seeds for the thin classes (ids y... from new phrasings, 40 per
   class; ids z... with courtesy wrappers, `gen.WRAPPED`, 450 per class, seed 202) in `train_seeds_extra.jsonl`.
4. `build.py assemble S rw_all.jsonl S/asm` (rw_all = the EVAL rows of A1 and all of A2), then the answer prompts
   (`prompts.py answers`, 930 of 1453 sampled: 480 no-tool, 450 after a result) and the judge prompts
   (`prompts.py judge`, 391 prompts of 6 items).
5. GPU job B1 (judge pass 1), `build.py judge_no`, `prompts.py rejudge`; GPU job B2 (judge pass 2, then the
   answers), then `build.py final S/asm ans_out.jsonl jd_out.jsonl docs/spikes/toolds2`,
   `contam.py`, `validate.py`, `build.py samples`.

The EVAL fixture paths under /tmp of the first seeds were moved (world.EVAL_MOVED; /tmp is emptied at boot) by
`build.py assemble`. Model outputs are not bit-reproducible: the committed files are the reference.
