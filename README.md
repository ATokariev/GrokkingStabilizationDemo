# Modular addition: prediction equivalence under hidden-unit ablation

**DEV-EXP7 · Evidence edition 1.0.0.** This package supports the exploratory example in §11.3 and Appendix E of the fourth structural-compression preprint. In each of five runs, two checkpoints could agree on the class of every input yet give different success verdicts after the same ablation. Two commands verify different parts of that observation.

## Run the checks

Extract the ZIP and open a terminal in the directory containing this README. Use 64-bit CPython 3.14 and NumPy 2.5.2. Both commands run on CPU. Installation requires the NumPy wheel or access to a package index. Verification itself runs offline. All experiment inputs are included.

**Windows PowerShell**

```powershell
py -3.14 -m venv ../dev-exp7-venv
../dev-exp7-venv/Scripts/python -m pip install -r requirements.txt
../dev-exp7-venv/Scripts/python verify_r1.py
../dev-exp7-venv/Scripts/python verify_r2.py
```

**Linux / POSIX shells**

```sh
python3.14 -m venv ../dev-exp7-venv
../dev-exp7-venv/bin/python -m pip install -r requirements.txt
../dev-exp7-venv/bin/python verify_r1.py
../dev-exp7-venv/bin/python verify_r2.py
```

For offline installation, use the same interpreter with `-m pip install --no-index --find-links ../wheels -r requirements.txt` and place a compatible NumPy wheel in the indicated directory. Once the environment is active, the two commands are simply `python verify_r1.py` and `python verify_r2.py`. Neither needs PyTorch. Each prints JSON to standard output and returns exit code 0 for PASS or 1 for FAIL. Successful output is canonical UTF-8 with LF and matches the corresponding file in `expected/`. The programs locate inputs relative to themselves and read the evidence without modifying it.

## R1 · Recount the five-run series

The frozen selection rule specifies five consecutive run IDs without outcome-based seed screening. Each trajectory used 30,000 full-batch AdamW updates (learning rate 0.001, weight decay 1, betas 0.9 and 0.999, epsilon 1e-8). The manifest gives the 163 recorded steps and both seeds for each run. R1 uses the recorded checkpoints.

For ordered inputs `0 ≤ a,b < 97`, entry `97*a+b` has target `(a+b) mod 97`. A baseline map is the vector of 9,409 top-1 classes in that order. R1 groups *all* baseline vectors in a run by exact byte equality, takes every unordered pair in each group, and verifies that the archived intervention maps cover exactly the resulting endpoints. It counts correct classes separately on the 4,704 training and 4,705 test inputs. The verdict is 1 exactly when both counts meet their inclusive thresholds, 4,657 and 4,470.

| Run | Baseline maps | Endpoints in equal pairs | Equal pairs | Pairs with a verdict flip | Flips, pair × dose |
|---:|---:|---:|---:|---:|---:|
| 1006 | 163 | 20 | 13 | 3 | 3 |
| 1007 | 163 | 11 | 7 | 1 | 1 |
| 1008 | 163 | 36 | 61 | 23 | 23 |
| 1009 | 163 | 8 | 4 | 1 | 1 |
| 1010 | 163 | 45 | 60 | 27 | 29 |
| **Total** | **815** | **120** | **145** | **55** | **57** |

There are 3,960 archived endpoint–dose maps including identity controls. R1 checks their counts and verdicts, compares the numerical columns of all 4,640 pair–dose records with five historical table fingerprints, and checks all 49 coordinates of the archived two-threshold sensitivity table. Its primary verdict always uses the fixed thresholds above. The grid offsets on each axis are −5, −2, −1, 0, 1, 2 and 5. A retained coordinate has the same nonzero flip direction as at the primary thresholds. A retained pair has at least one such coordinate.

Among the **55 pairs selected by a verdict flip**, response maps differ at 28–32 of the 32 nonzero doses. Runs 1008 and 1010 contribute 50 of these pairs. Pairs share checkpoints, and all runs share a split. These are descriptive counts for this collection.

**Split and masks.** The master seed is 123456789. The first eight bytes of SHA-256 of the UTF-8 string `SCGA-SEED-V1|master|tag[|index...]`, read as an unsigned big-endian integer modulo 2^63, yield each seed. Tags are `split`, `calib-train|run` and `calib-mask|run|0`. The split seed is 1105682823235504541. Rank input indices by the raw digest of `SCGA-SPLIT-V1|split_seed|index`, breaking ties by index. Use the first 4,704 for training and the rest for testing, sorting each partition by increasing index. The SHA-256 of their concatenated little-endian int64 arrays is `98c59808aef943222b4f1a7d8d5487b83fa6452c5b383b6c7320648692d6f30e`.

Within each run, rank the 128 hidden-unit IDs by the raw digest of `SCGA-MASK-PERM-V1|mask_seed|unit`, breaking ties by unit ID. Dose k zeros the first k ranked units after ReLU, with no rescaling. The two checkpoints in a pair use the same mask. Dose 0 is the identity. All integer substitutions in these payloads use ordinary decimal digits.

## R2 · Recompute the published witness from weights

R2 loads two named float32 parameter exports from run 1008. It evaluates the full 194 → 128 ReLU → 97 network for steps 26,000 and 28,500. The training and test partitions are two separate batches. Each input concatenates two one-hot vectors. The computation is `hidden = relu(X @ W1.T + b1)`, followed by `logits = (hidden * mask) @ W2.T + b2`. At dose 0 the hidden vector is used directly. The smallest maximizing class index wins ties. Predictions are placed back in canonical input order. R2 compares discrete classes, counts, Hamming distances and verdicts. Logits are outside the evidence contract.

| Step | Baseline errors | Training correct at k=23 | Test correct at k=23 | Verdict |
|---:|---:|---:|---:|---:|
| 26,000 | 0 | 4,693 | 4,472 | 1 |
| 28,500 | 0 | 4,686 | 4,467 | 0 |

The distance between the two response maps at dose 23 is **376** (24 train, 352 test). Holding the training threshold fixed, every integer test threshold from 4,468 through 4,472 separates the two verdicts. The response maps differ at all 32 nonzero doses. The two verdicts are (1,1) at doses 1–22, (1,0) at 23 and (0,0) at 24–32. Both expected outputs contain the full 33-dose Hamming profile.

Historical reference classes were computed with CPU PyTorch linear layers in float32. The independent NumPy implementation uses the same operation order and partition sizes. Exact agreement here refers to the discrete prediction at every input.

R2 checks **66 maps and 620,994 classifications**. A different floating-point implementation may change a class near a tie. The command reports any changed class with its step, dose and canonical input index, and exits with FAIL even if the two verdicts survive. The conclusion concerns these recorded runs, masks and thresholds. It does not establish the training origin of all checkpoints, population prevalence, or a mechanism of grokking.

## Files, provenance and citation

- `data/<run>/baseline.npz` contains update indices and the original uint8 baseline predictions. `masks.npz` contains the original unit permutation and the 33 masks. `interventions.npz` contains endpoint indices, doses, uint8 class maps, counts and realized masks from the historical checkpoint evaluation. `data/1008/weights-*.npz` contains the four named parameter arrays at each of the two cited steps. The numeric files and `reference/threshold-grid.csv` retain their source bytes.
- `provenance.json` identifies the source collection, frozen experiment manifest, each original member and the projection of the historical numeric rows. It lists the scientific contract needed to rebuild the split and masks. The new verification programs, expected outputs and public manifest are derivatives. No prior archive is required to run either command.
- `SHA256SUMS.txt` covers every other distributed file, including both verifiers and their expected outputs. To identify the entire distribution, compare the ZIP's SHA-256 with the value supplied independently with this edition. Use `CITATION.cff` for attribution.

## Licenses and attribution

Copyright © 2026 Artem Tokariev.

- The verification programs (`verify_r1.py`, `verify_r2.py`, `evidence.py`) and setup files (`requirements.txt`, `.gitattributes`) are licensed under the [MIT License](LICENSES/MIT.txt).
- The author's experimental data, both weight exports, the reference and expected results, and the accompanying documentation and metadata (README, provenance, citation and checksums) are licensed under [Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt). Attribute Artem Tokariev, link to the [edition](https://github.com/ATokariev/GrokkingStabilizationDemo/releases/tag/v1.0.0) and the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/), and indicate any changes.

Third-party software retains its own licenses.
