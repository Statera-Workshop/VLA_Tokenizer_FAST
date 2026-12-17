# VLA_Tokenizer_FAST

**Phase 2 item `FAST_Action_Tokenization` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled FL36 data; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| FAST_Action_Tokenization | M08 control.action_policy (tokenizer) | none (DCT + BPE, no network) | inference only | pass | 0.998 (1 seed) |

## Method

physical-intelligence/fast tokenizer (universal) and a copy fitted on the PushT train chunks: encode / decode held-out chunks, reconstruction R2 and tokens per chunk.

Paper: Pertsch et al., FAST: Efficient Action Tokenization for VLA Models (arXiv:2501.09747)

## Results (LeRobot PushT action chunks (16 x 2))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| pol_fast | 777 | pass | recon_R2_PushT | 0.998 | - -> - | 0.00 | r2_universal=0.998, r2_fitted=0.998, tokens_per_chunk_universal=5.200, tokens_per_chunk_fitted=4.620, peak_vram_gb=0.000 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python policy_pusht.py --model fast --name pol_fast
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- FL36 is synthetic and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
