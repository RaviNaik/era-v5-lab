# Team 10 (Post-training): Lab 5 evidence list

**Owner of this list: saitej123, team lead (named in `results/week5_plan.md`). Draft of 2 Dec 2026 by RaviNaik for the lead's review; please correct any row.** Due: Wed 2 Dec, 7:00 AM IST for the first target; TSAI moved the deadline for the open items to Wed 2 Dec, 7:00 PM IST.

`#N` is a pull request on `theschoolofai/era-v5-lab`; `fork #N` is a pull request on the team fork `saitej123/era-v5-lab`. Paths are relative to `teams/10-post-training/`.

## How to read it

A row is **done** when its output is on `main` (or in a PR named in the row), a reviewer can reproduce it from the command in the row, it passes the check TSAI names, and every difference from that check is written down. The longer wording of each row, with the differences from TSAI's reference checks, is in `results/lab5_summary.md`; this list gives the owner, the pull request, the command and the result, and links the rest. Each number in a row has its source in the same row.

Commands run from `teams/10-post-training/` unless a row says otherwise. The results in the "Re-run on 2 Dec" column were produced on 2 Dec 2026 at `44f29fe3` (the gate branch, whose Team 10 folder equals `main`), Python 3.11.16, CPU, offline container, shared machine.

## 1. Brief items

| Item | Owner | On `main` via | Files | Command | Re-run on 2 Dec | Status | Not measured / gaps |
|---|---|---|---|---|---|---|---|
| I1. Channel ack and evidence owner | saitej123 | none (posted in G10) | this file | none | none | Done | none |
| I2. Close `#781` with the two reader OKs | Team 10 | `#861`, `#932` | `rl/indic/templates/indic_templates.yaml` (7 `train`: 5 `hi`, 2 `ta`) | `cd rl/indic && python generate.py --templates templates/indic_templates.yaml --check`; `cd rl && python reward.py --check-all --type indic` | the first ends `mr_f5_passage_neg_order: OK` (every template OK); `{"checked": 12, "wrong": 0}` | Done | none |
| I3. Staging recipe for the dry-run-2 jobs | Team 10 | `#882` (`52b9b2c4`), `#960` (`fc90ca04`) | `jobs/2026-11-28-g10-dryrun2-staging-recipe.md` | `sha256sum -c` on the 7 staged inputs | not re-run (inputs not staged) | Done (Team 10 side) | TSAI has not staged the 7 inputs (TSAI-1) |
| D0. Data request to Teams 1 and 2; RL code top-up | Team 10 | `#882`, `#985` (`0cfd8c42`), `#1063` (`390181e7`) | `docs/data_request_teams1_2_v1.md`, `rl-data/build_code_topup.py`, `rl-data/manifests/rl_code_topup_cf_v1.json`, `results/rl_code_topup_cf_v1.md`, `jobs/2026-11-29-rl-code-topup-cf-v1.md` | `python -m pytest rl-data/test_code_topup.py -q` | `72 passed in 2.26s` | Done; top-up **not for training** | pool `402956d1…` waits for TSAI storage (TSAI-3) and Team 9's check on the stored file (T9-2) |
| T1. Licence row for every new source | Team 10 | `#960`, `#1022` (`65843d0c`), `#1040` (`50108f85`), `#1063` | `licences/licence_table.md`, `sft/results/sft_v1_hf_pins.json` | `python -m pytest tests/test_specs.py -q` | `5 passed in 0.03s` | Done | open TSAI rulings: `results/indic_inventory_sync_v1.md` section 3 (TSAI-5) |
| T2. Confirm Team 3's special-token list | Team 10 | `#873` (`c6251863`), `#882` | `special-tokens/special_tokens_v1.md` | token-ID tests in `tests/` | not re-run | Done | none |
| T3. Indic prompts inventory | Team 10 | `#882`, `#960`, `#1040`, `#1063` | `rl/indic_prompts_v0.md`, `results/indic_inventory_sync_v1.md` | `cd rl && python reward.py --check-all --type indic` | `{"checked": 12, "wrong": 0}` | Done | only `hi` and `ta` have `train` templates; the other languages wait for readers (T2-1 to T2-3) |
| T4 + D1. Base-to-chat plan; SFT plan; small SFT run | Team 10 | `#882`, `#960`, `#1022` | `docs/post_training_plan_v1.md`, `docs/sft_non_indic_freeze_v1.md`, `results/small_sft.md`, `results/small_base_to_chat.md` | `sft/tests/forgetting.py` verdict | not re-run | Done | small public models only; the capstone SFT run waits for dry run 2 (TSAI-2) |
| D2 + Rule 6. Hybrid Muon, DT SFT and GRPO, recompute, gradient coverage | Team 10 | `#882`, `#960`, `#1022`, `#1072` (`bf8be279`) | `capstone/hybrid_optim.py`, `dt/run_lab5_dt_study.py`, `results/lab5_dt_study.md`, `results/lab5_dt_muon_recompute.md`, `results/lab5_gpu_muon_recompute.md`, `results/lab5_grad_coverage.md` | the gradient-coverage lists in `results/lab5_grad_coverage.md` | not re-run | Done | DT `.gate` under Muon at matched learning rate is a negative result; DT stays a candidate until TSAI decides after dry run 2 |
| D2 (30 Nov). TSAI short rehearsal | Team 10 | `#1072`, `#1092` (`d31ba435`) | `results/tsai_rehearsal_20261130.md`, `results/tsai_rehearsal_20261130_evidence/`, `results/tsai_rehearsal_20261130_addendum.md` | see the two result files | not re-run | Done; router freeze holds on the stand-in | RL reward does not rise in the dense short chain; B5 and B7 documented, not fixed (`results/lab5_summary.md`) |
| D3. GRPO setup, small run, Team 8 metrics feed, Muon resume | Team 10 | `#882`, `#960`, `#1072` | `rl-loop/train.py`, `rl-loop/metrics_feed.py`, `results/small_rl.md`, `results/dt_then_rl.md`, `results/lab5_grpo_dt_vs_fft.md` | `python -m pytest rl-loop/test_lab5_team8_and_muon_resume.py -q` | `2 passed in 7.97s` | Done | Team 8 has not confirmed the six new feed fields in writing (T8-1) |
| T5 + D4. Fast RL rollouts; quantized-rollout GRPO | Team 10 | `#960`, `#965` (`9ef87216`), `#964` (`e581058f`), `#929` (`e00603f5`), `#987` (`a11e6e2f`), `#1008` (`4e9aa524`), `#1072` | `rl/fast_rollouts_v1.md`, `rl-loop/quant_rollout.py`, `rl-loop/rollout_check.py`, `results/lab5_quant_rollouts.md` | `python -m pytest rl-loop/test_rollout_check.py -q` | `23 passed in 7.49s` | Done | `objective_v1` on quantized rollouts lost the RL gain in the public 0.5B MBPP study (no MBPP test-split item in training, TSAI ruling on `#1072`) |
| D5. Forgetting vs learning separation | Team 10 | `#882`, `#960`, `#1072` | `sft/tests/forgetting.py`, `capstone/forget_bpb_kept.py`, `capstone/watcher_rows_to_report.py` | `0.05` bpb limit; `max(2 x combined stderr, 0.01)` on benchmarks | not re-run | Tooling done | Tier B watcher rows on the dry-run-2 arms wait for TSAI-2, then Team 9 (T9-3) |
| D6. Waste elimination | Team 10 | `#882`, `#960` | `capstone/dryrun2_dt_compare.py`, `rl-loop/rollout_cache.py`, `dt/test_lab5_grpo_and_cache.py` | `python -m pytest dt/test_lab5_grpo_and_cache.py -q` | `2 passed in 3.37s` | Done | none |

## 2. Work merged on 1 and 2 Dec

| Item | Owner | Pull request | What it shows | Command | Re-run on 2 Dec | Status |
|---|---|---|---|---|---|---|
| G10-c. SFT resumes mid-run (defect B3) | RaviNaik (fork #219); saitej123 (`#1108`) | `#1108` (`d9c85f4e`), fork #219 (`e8b0f3dd`) | a run killed mid-run and resumed on the CPU stand-in matches the uninterrupted run in every loss and in the saved model's sha256; the test fails when the restore is removed | `python -m pytest capstone/test_sft_g5_resume.py -q` | `17 passed, 13 skipped in 11.79s` (9 skipped need a CUDA GPU, 4 need `G10_STANDIN_ADAPTER`; the CUDA numbers are in the PR) | Done |
| G10-e. Restart through Team 7's Checkpointer | RaviNaik | fork #221 (`3191af7a`) | `sft_g5.py --save-every` with `--team7-ckpt-remote` commits and restores through Team 7's Checkpointer; Team 7's 8 review points addressed | `python -m pytest capstone/test_sft_g5_resume_team7.py capstone/test_team7_ckpt_save.py -q` | `56 passed, 14 skipped in 74.50s`; `4 passed in 4.13s` | Done; open: torch 2.7.1 cannot restore a never-updated parameter (Team 7 finding 1) |
| G10-d (tooling). Decontamination runner takes a fingerprint set by name | RaviNaik | fork #222 (`ed0ddc15`) | `--fingerprint-version` | see the PR | not re-run | Done; the 19-set rerun waits for TSAI-6 |
| cf-v3 manifest test | RaviNaik | fork #225 (`fa71aea9`) | the test checks Team 9's tool hashes at the pinned commit, so a change to Team 9's files on `main` does not fail it | `python -m pytest sft/test_ocr2_codeforces_join.py -q` | `12 passed in 2.51s` | Done |
| OCR-2 Codeforces join (G10-4) | f20201351h-maker | fork #223 (`04fccbb0`) | the amended job `jobs/2026-12-01-ocr2-pack-v1-p1536-cf-v3.md` (access-list exception ruled on `#1151`, fails closed) | same test file | same | Done; the run itself is TSAI-7 |
| rl-loop on an Apple GPU | sourav-dhar | fork #220 (`19d8a658`) | float64 steps on the CPU | see the PR | not re-run | Done |
| Chat template re-embed (T12-1) | SomaKorada07 | fork #227 (`3800c32d`) | Team 10's template, Team 12's copy and Team 3's embedded copy are all sha256 `b50f38045320…` (4,100 bytes) | `sha256sum` of the three files | not re-run | Done |
| G10-a. Model-card text for Team 11 | Team 10 | `#1097` (`b95bfffa`), `#1102` | Intended use, Post-training, Alignment; licence paragraph narrowed to the 28 Nov rule | none | none | Done |

## 3. Marathi RL templates (G10-6)

| What | Owner | Pull request | Evidence | Status |
|---|---|---|---|---|
| 37 Marathi (`mr`) templates as `eval`, person-written by Team 10; 185 review items | thinkTinkerGreen; reviewed by RaviNaik, SomaKorada07 | `#1170` (merged 1 Dec 22:00 IST, `1fc362b1`), fork #226 (`6e994ff3`) | `rl/indic/templates/indic_templates.yaml`, `rl/indic/review/mr_review_v1.md`; v3 decontam 0 flagged of 8,248 | Done; the answer keys had defects (below) |
| `generate.py --allow-fewer` and the review exclusion | SomaKorada07 | fork #228 (open, head `1de0b36e`) | `112 passed in 5.43s`; 8,266 items, 185 review prompts excluded; four templates keep fewer than 200 items (13, 7, 19, 27) | Open: merge first |
| Marathi answer keys, accepted forms and first-reader corrections; regenerated review sheet | RaviNaik | fork #230 (open, head `e2eae651`; merge after fork #228) | with fork #228's head merged in: `python -m pytest rl/indic -q` gives `120 passed in 10.67s`; `python generate.py --templates templates/indic_templates.yaml --per-template 200 --seed 1234 --allow-fewer` (in `rl/indic/`) writes 8,266 items (6,666 Marathi, 1,400 train), sha256 `ffb2fa76467246c91c09dc1dce75e3c0e091c4863411ef44995c1d45f13da438`, 0 flagged and 0 canary hits on fingerprints v3, v3.1 and v3.2; Team 9 reports 0 flagged of 8,266 on v3.2 for the same combination (G9 message, 2 Dec) | Open |
| Reader sign-offs | Team 2 | `saitej123/era-v5-lab#226` thread | first read by avnishbm: 155 OK, 25 FIX, 5 UNSURE (the FIX rows are applied in fork #230 as the reader wrote them); second read by VijayPatil pending | Open |
| Marathi decontamination on the final items | Team 9 | none yet | Team 9 will run once forks #228 and #230 are merged and cite a run on `main` | Open |
| `mr_review_v1.md` wording left for a Marathi writer | Team 2, Team 10 | listed in the top block of the review sheet in fork #230 | the `मध्ये` phrases of `mr_f2_shambhar_and_half`, and the `ने` joins and `खेळ केले` of `mr_f5_passage_neg_order` (the reader marked them for a writer); keys not yet read by a Marathi reader: `मुलगे`, `आश्विन`, the bare place names, `भाजी आणली` | Open |

## 4. Other open pull requests of Team 10

| Pull request | Owner | What it does | Status |
|---|---|---|---|
| fork #229 | thinkTinkerGreen | `decontam_run.py --reuse-clean` uses a spawn context (no fork in a threaded process) | open; reviewed (48 passed, 1 skipped on 3.12; 49 passed on 3.11); two test notes and the PR body to fix |
| fork #231 | RaviNaik | skips the two `templated_telugu_news` rows on Team 9's drop list (`#1043`), by 0-based file position | open; the positions were checked against the Hugging Face rows API, the benchmark was not read; Team 9 to confirm |

## 5. Open items outside Team 10's hands

| ID | Item | Owner | Blocks |
|---|---|---|---|
| TSAI-1 | Stage the 7 dry-run-2 inputs; fix the Docker runner on the job machine | TSAI | TSAI-2 |
| TSAI-2 | Run DT vs LoRA vs full fine-tuning and DT-then-RL on `dryrun2-1234` | TSAI | T9-3, the method decision, the capstone SFT and RL numbers |
| TSAI-3 | Store the code top-up pool `402956d1…` | TSAI | T9-2, RL training on the top-up |
| TSAI-4 | Stage `xLAM-60k` without the 184 rows flagged by fingerprints v3 (`#1068`) | TSAI, Team 1 | tool-use SFT share |
| TSAI-5 | Rulings on the open `#1039` rows and on `sft-indic-assameseqa-author` | TSAI | Indic SFT pool |
| TSAI-6 | Gate ruling for the 19-set SFT rerun (`--min-hits 1` or a coverage threshold) | TSAI | G10-d |
| TSAI-7 | Run the amended OCR-2 job | TSAI | OCR-2's 69,690 held Codeforces rows |
| T8-1 | Written confirmation of the six new metrics-feed fields | Team 8 | D3 dashboard panels |
| T9-1 | `#1043` step 2: both benchmark-derived Indic sets have fingerprints in v3 (`#909`), so Team 10's SFT outputs exclude them; Team 9 also listed two `templated_telugu_news` rows to drop (fork #231) | Team 9 | closing `#1043` |
| T9-2, T9-3 | v3 check on the stored top-up pool; Tier B watcher rows on the dry-run-2 arms | Team 9 | RL training on the top-up; D5 result |
| T2-1 to T2-3 | `te` F1/F6; templates and readers for `kn`, `gu`, `ml`, `or`, `pa` (`mr` is in section 3) | Team 2 | Indic RL coverage |

## 6. TSAI rulings recorded here

- **MBPP (`#1072`, 30 Nov):** public-model method studies on MBPP are allowed on four conditions (train only on MBPP's train split and score only on its test split; a Team 10 row in Team 9's access list; no MBPP item in any lab data pool, template or SFT/RL set for our model; each note says at the top that it is a public-model method study). Wording in `results/lab5_summary.md` section 3.
- **RLVR-GSM surrogate (`#1092`, 30 Nov):** trains only on GSM8K's train split, which needs no access-list row; GSM8K test items never enter training.

## 7. What this list does not show

- No result on the capstone model: every post-training number comes from public surrogate models or stand-ins. The dry-run-2 jobs have not run, and the location of the real dry-run-2 checkpoint is not known to Team 10.
- No choice of SFT or RL method: DT, LoRA and full fine-tuning stay candidates until TSAI decides after dry run 2.
- No model licence or release scope: those are TSAI's decision (Lab rule 7).
- Rows marked "not re-run" are as reported in the merged pull requests; they were not re-run on 2 Dec.

Corrections: tell saitej123 or RaviNaik in G10, or edit this file in a pull request.
