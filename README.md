# Swin2SR 2x super-resolution pipeline

DIMER inference wrapper for **Swin2SR classical-sr-x2-64** (`caidas/swin2SR-classical-sr-x2-64`), pinned to an immutable Hugging Face revision and loaded only from a digest-verified local snapshot. The pipeline upscales one RGB image by exactly 2x and returns a uint8 array; it is the classical (bicubic-degradation) variant, not a compression-artefact or real-world restorer.

## Upstream alignment

- Model: `caidas/swin2SR-classical-sr-x2-64`
- Revision: `cee1c923c6a37361c6e5650b65dcf4be821e5d52`
- Upstream weight license: Apache-2.0
- Upstream task: single-image super-resolution, x2
- Repository adaptation: a bounded fine-tuning contract (`evaluate`, `adapt`, `save_artifact`, `from_artifact`) over the last encoder stage and the reconstruction tail with the L1 loss; the base weights are never modified on disk

## Quick start

```python
from PIL import Image
from swin2sr_super_resolution_pipeline import Swin2SRPipeline, psnr

pipe = Swin2SRPipeline.from_pretrained()            # stages + verifies weights/swin2sr-x2-64 first
result = pipe.upscale(Image.open("small.png"))      # sides 8–512 px, one image per call
Image.fromarray(result["image"]).save("large.png")  # uint8 (2H, 2W, 3)
print(result["input_size"], "->", result["output_size"])

# optional: score against a caller-supplied high-resolution original of the same shape
# print(psnr(result["image"], reference_uint8))
```

Install into a Python 3.12 environment that already holds the pinned dependencies with `pip install -e . --no-deps`; run `pytest -q -o addopts= tests` for the offline test suite (no weights needed). On a fresh clone the manifest is committed but the weights are not: `Swin2SRPipeline.from_pretrained(allow_download=True)` fetches exactly the missing manifest-listed files at the pinned revision, then verifies them.

## Weights layout

```
weights/swin2sr-x2-64/
  dimer-base-manifest.json   # modelId, revision, per-file bytes + SHA-256
  config.json
  preprocessor_config.json
  model.safetensors          # git-ignored, 48,460,660 bytes
  README.md
```

## Adaptation contract

```python
from swin2sr_super_resolution_pipeline import (
    Swin2SRPipeline, bicubic_baseline, build_sample_dataset, fetch_corpus, load_byod_dataset, read_corpus, split_dataset,
)

splits = build_sample_dataset(read_corpus(fetch_corpus()), seed=42)   # 360 CC0 iNaturalist crops, 216 / 48 / 96
# or: splits = split_dataset(load_byod_dataset("my_photos.zip"), seed=42)  # your HR images, cropped + degraded the same way

pipe = Swin2SRPipeline.from_pretrained()                              # cuda:0 if available, else cpu
bicubic = bicubic_baseline(splits["test"])                            # psnr, ssim, per_category
frozen = pipe.evaluate(splits["test"])
result = pipe.adapt(splits["train"], splits["validation"], epochs=5, lr=1e-4, trainable_stages=1)
adapted = pipe.evaluate(splits["test"])
pipe.save_artifact("outputs/adapter")                                 # adapter.safetensors + manifest.json
again = Swin2SRPipeline.from_artifact("outputs/adapter")
```

- Records are `{id, lr, hr, category?}`: `hr` a PIL image with sides that are multiples of 16 px within 16..1024 px, `lr` exactly half its size; `validate_dataset` checks the shape (8..5,000 records, unique ids). `degrade(hr)` is the stated degradation — bicubic ÷2 then JPEG at `JPEG_QUALITY` (40) — and `split_dataset` de-duplicates by decoded high-resolution pixels; `check_split_disjoint` asserts no image is shared.
- The default sample (`samples.py`) is the 360 CC0 iNaturalist bird photographs also pinned by the fleet's SigLIP 2 tutorial (photo id, byte size and SHA-256 per file; fetched from the open-data bucket; cached git-ignored under `weights/inat-birds/`), each cut to a centred 192-px reference and its 96-px input; `build_sample_dataset` draws 36 / 8 / 16 per species.
- `evaluate(records)` upscales every record's input through `upscale` and returns `sr_metrics` (`metrics.py`): PSNR (dB, RGB) and SSIM (luma, 11-tap Gaussian window, 5-px border excluded), overall and per category, plus `per_record`, `verdict` (`measured` / `measured-small-sample`) and `adapted`. `nearest_baseline` and `bicubic_baseline` are the two non-neural references the tutorial scores beside the model.
- `adapt(train, val=None, *, epochs=5, lr=1e-4, batch_size=8, trainable_stages=1, seed=0, progress=None)` trains only the last `trainable_stages` residual Swin stages, `conv_after_body`, the pixel-shuffle upsampler and `final_convolution` (2,463,011 of 12,091,571 parameters by default) with the L1 loss the checkpoint was trained with; AdamW without weight decay, gradient clipping at 1.0, seeded shuffling; epoch 0 records the frozen model and the epoch with the highest validation PSNR is kept. Training records must share one input size. The update is transactional: an exception restores the frozen weights.
- `save_artifact(dir)` writes the trained tensors as `adapter.safetensors` plus a `manifest.json` (format `org.valcorza.swin2sr-x2-64.adapter.v1`: base id, revision and weight digest, tensor names, file size and SHA-256, training configuration, epoch history); `from_artifact(dir)` re-verifies the base snapshot, checks the manifest, the digest and the exact tensor set before deserialising, refuses any tensor outside the encoder stages and the reconstruction tail, and overlays the tensors onto a freshly loaded base.

## Input ceilings

`MIN_INPUT_SIDE = 8`, `MAX_INPUT_SIDE = 512` (512x512 takes 34 s on the reference CPU; the 1024 px measured during the card pass took 160 s and was ruled out for DIMER); one image per call. See `MODEL_CARD.md` for the measured timings behind those numbers.

## Tutorials

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/swin2sr-super-resolution-pipeline/blob/main/tutorials/swin2sr_super_resolution_colab.ipynb)

`tutorials/swin2sr_super_resolution_colab.ipynb` is declared `E2E` (kind `TUTORIAL`) under DIMER Notebook Specification 2.5 and is **standalone** (§4): generated by `tools/build_notebook.py`, it carries the package's three modules (`pipeline.py`, `metrics.py`, `samples.py`), the model identity, the 4-file manifest digests and the runtime pins, so the exported notebook runs without this repository (parity enforced by `tests/test_notebook_parity.py` and `tools/validate_release_assets.py`; see `tutorials/README.md`). It stages and digest-verifies the snapshot, fetches 360 digest-pinned CC0 iNaturalist photographs and pairs them under a stated degradation (192-px reference crop; input = bicubic ÷2 + JPEG 40), splits them per species without leakage, upscales a synthetic scene through the inference contract with an input manifest and a rejection probe, scores the frozen model's PSNR and SSIM on the 96 held-out crops beside the nearest-neighbour and bicubic baselines (the frozen model is below bicubic on this input), runs a bounded fine-tuning of the last encoder stage and the reconstruction tail with the L1 loss and validation-PSNR epoch selection, re-scores the held-out split per species, re-upscales the scene and four crops as side-by-side panels, exports the adapter and reloads it with verified pixel parity, and writes `swin2sr_super_resolution_train.csv`, `swin2sr_super_resolution_input_manifest.json`, `swin2sr_super_resolution_output_frozen.png`, `swin2sr_super_resolution_output_adapted.png`, `swin2sr_super_resolution_evaluation_report.json`, `swin2sr_super_resolution_examples/`, `swin2sr_super_resolution_adapter/` and `swin2sr_super_resolution_result.json` under `outputs/`.

**Configuration and test sets (row 88 review, 2026-10-18).** The earlier default (one trainable stage at 1e-4) was accepted because it beat bicubic on the 96-crop test split, and no other configuration had completed. The configuration is now chosen by a validation grid pre-registered in `docs/swin2sr-preregistration.md` before any run (C0 one stage at 1e-4, C1 one stage at 2e-4, C2 two stages at 1e-4; 0.10 dB tolerance on best-epoch validation PSNR; the frozen model kept unless beaten by 0.10 dB). The grid runs by default on a GPU; on CPU it is off and the run is exploratory. The 96-crop split is now the **exposed development test**, and a **fresh test** of 144 iNaturalist photographs (24 per species, CC0, one per observer, observers disjoint from the sample and the fleet's other pins; `FRESH_TEST_RECORDS`, `docs/fresh-test-draw.json`) is scored only under the pre-registered settings. The first hosted run with those settings (2026-10-18) is the evaluation of record; its fresh-test reading is in `docs/release-verification.md`.

The default path runs on CPU and uses CUDA automatically when present (about 25 minutes on the build workstation's CPU after the downloads, longer on a 2-vCPU hosted runtime; about 7 minutes on an RTX 5070 Ti). The metrics it prints are one seeded split of one 360-crop sample under one degradation — evidence that the adaptation contract works, not a restoration benchmark or production-fitness evidence.

## Release status

**Candidate** — the current blob `4bc456e5` (`fdeb291`, branch `deps/transformers-5.20.2`: transformers 5.20.2 and huggingface-hub 1.32.0, the recompiled lock and the PIL image processor named in the loader) passed its default path on a hosted Colab Tesla T4 on 2026-12-11 (Colab CLI `colab exec -f`, not a browser `Run all`; 13/13 code cells, one pass, no restart, 0 errors, 1590.2 s wall; a reproduction under the pre-registered settings: the grid kept C0, fresh test PSNR frozen 24.508 → selected 25.398; reload parity 8/8). Every printed quality result equals the 2026-11-03 run of `afb553b9` under transformers 4.57.6; candidate run times and peak GPU memory bytes differ (figures and masking in `docs/release-verification.md`). Only the default path ran under 5.20.2: the scripted DAT20 refusal was not re-run for this blob (its last recorded run is of `afb553b9`, 2026-11-03), and neither was a hosted BYOD input. The hosted runs of earlier blobs, including `afb553b9` and `5c9364c4`, are history for it (REL14). The blob between `afb553b9` and this one, `02eb9629` (`main` at `46372d4`, after the 2026-12-07 filelock 4.3.3 merge), has no recorded hosted run. The remaining gates for this blob are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser `Run all`); the notebook stays Candidate. The optional Section 10 experiment has no hosted run on this blob either (the default run printed `skipped (RUN_EXPERIMENT = False)`), so that gate is also open.

History (REL14): the blob `afb553b9` (`main` at `ac727f8`, after the 2026-11 lock upgrades; it was the current blob on 2026-11-03 and is history since the 2026-12-07 filelock 4.3.3 merge) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-03; 13 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_PATH=/etc/hostname`: exactly one `Refused:` line at cell `swin2sr_super_resolution-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `5c9364c4`, are history for it (REL14). The remaining gates for this blob are REL12 (a hosted BYOD run with an accepted input) and REL2 (a browser `Run all`); the notebook stays Candidate. The optional Section 10 experiment has no hosted run on this blob either (the default run printed `skipped (RUN_EXPERIMENT = False)`), so that gate is also open.

History (REL14): The blob `5c9364c4` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades; regenerated from `4d8662e`: a refused BYOD input is one `Refused: <file>: <reason>` line, and a FRESH_TEST_DIGEST mismatch of the pinned fresh test now stops with its traceback instead of a refusal-style message; DAT20) passed its default path on 2026-10-29 (13/13 code cells, one pass, no restart, 0 errors; a reproduction under the pre-registered settings, fresh test PSNR frozen 24.508 → selected 25.398) and its scripted DAT20 refusal on 2026-10-29 (`USE_BYOD=True;BYOD_PATH='/etc/hostname'`: exactly one `Refused:` line at cell `swin2sr_super_resolution-16`, no traceback, earlier cells clean, VM released) on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`; REL14), and the runs named below, of `abbfe78e` and earlier blobs, are history for it. The 2026-09-20 Kaggle T4 run of blob `41a0b631` (commit `e703ad1`) needed a manual restart after the install cell (11/11 ok (1 restart after install cell)), so it is not a one-pass `Run all` and not promotion evidence (review finding S2R-M1, 2026-10-05); the review-fix blob `c3ddc101ec53` (commit `2be467b`; uv isolated environment, guided layer, S2R-M1..M4 / S2R-m1 fixes, worker google.colab ModuleSpec stubs) completed one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-09 (Colab CLI 0.7.4 sequential execution, 13/13 code cells, 913.5 s session wall; nearest 25.29 / 0.764, bicubic 26.31 / 0.797, frozen 25.92 / 0.785, adapted 26.91 / 0.816, epoch 5 kept; clean scene 37.1 → 33.5 dB; reload parity 8/8, max difference 0); the record is in `docs/release-verification.md` and `STATUS.md`. On 2026-10-18 the first hosted pre-registered run, of `e6a7fa2` / `eb13bd63`, is the evaluation of record (fresh Colab Tesla T4, 2026-10-18, Colab CLI 0.7.4 sequential execution, 13/13 code cells, 0 errors, 1615.7 s session wall): the grid kept C0 (validation PSNR C0 26.784, C1 26.833, C2 26.933 dB; C2 fitted at 11.94 GiB peak CUDA memory, no out-of-memory error), and on the 144-photograph fresh test the selected model scored 25.398 dB / 0.773 against frozen 24.508 / 0.744 and bicubic 24.868 / 0.753 (paired gain over frozen +0.89 dB, 95 % CI 0.817 to 0.967, 144 of 144 crops; over bicubic +0.53 dB, CI 0.461 to 0.604, 142 of 144; both *improved* under amendment 1). A reproduction of the pre-registered evaluation (REL13), the 2026-10-18 Colab T4 run of `7ada094` / `abbfe78e` (13/13 code cells, 0 errors, 1952.9 s session wall), printed every grid and fresh-test figure equal to the record and kept C0 (unrounded margin of C2 over C1: 0.0993 dB). REL12 BYOD exercise (path-based and upload) and the optional Section 10 experiment are pending on a hosted runtime, so the status stays Candidate (REL14). Static and unit checks — including the standalone generator parity checks — are necessary but were never the evidence; the hosted run is. Since 2026-10-09 the notebook builds its own isolated `uv` Python 3.12.12 environment from the hash-locked `tutorials/requirements-colab.lock.txt`, so nothing is installed into the kernel and `Run all` needs no restart (Linux x86_64 runtimes only).

## Documentation

- `MODEL_CARD.md` — MODEL_CARD_SPEC 1.1 card, provenance digests, input/output contract, measured runtime.
- `docs/WEIGHTS.md` — weight provenance and hosting notes.
- `STATUS.md` — release status.

## Licensing

This repository's code is Apache-2.0 (see `LICENSE`). The upstream weights are Apache-2.0; see `docs/WEIGHTS.md` and `MODEL_CARD.md`.

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
