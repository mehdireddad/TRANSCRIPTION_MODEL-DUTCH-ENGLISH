# Training Plan & Milestones

## Phase 0: Foundation (Week 1-2) ✅ DONE
- [x] Set up project structure and virtual environment
- [x] Install all dependencies, verify GPU access
- [x] Implement audio preprocessing pipeline (WAV -> Mel Spectrogram)
- [x] Train BPE tokenizer on transcript corpus
- [x] Build dataset class that loads audio + transcript pairs
- [x] Write unit tests for preprocessing and tokenizer

## Phase 1: Model Implementation (Week 2-3) ✅ DONE
- [x] Implement multi-head attention from scratch
- [x] Implement positional encoding (sinusoidal)
- [x] Build encoder: Conv subsampling + Transformer blocks
- [x] Build decoder: Transformer blocks with cross-attention
- [x] Assemble full encoder-decoder model
- [x] Verify forward pass works with dummy data
- [x] Count parameters, verify shapes at every stage

## Phase 2: Training Pipeline (Week 3-4) ✅ DONE
- [x] Implement training loop with mixed precision (fp16/bf16)
- [x] Implement learning rate scheduler (warmup + cosine decay)
- [x] Add gradient clipping (max_norm=1.0)
- [x] Implement data collation with dynamic batching by audio length
- [x] Add SpecAugment data augmentation
- [x] Add TensorBoard logging (loss, LR, WER)
- [x] Add checkpoint saving/loading

## Phase 3: Initial Training (Week 4-6) ⚠️ NEEDS RETRAINING
- [x] Train Tiny model on FLEURS (~5000 steps completed)
- [ ] Target: WER < 25% on test-clean ❌ Current: ~97% (model under-trained, repetitive outputs)
- [x] Implement greedy decoding for evaluation
- [ ] Debug and fix issues (repetitive outputs need more training steps + lower LR)
- [x] Implement beam search decoding
- [ ] Target: WER < 20% with beam search

### Recommended next training run:
```bash
# Re-train Tiny with better hyperparameters (50K steps, lower LR, more warmup)
python scripts/train.py --profile tiny-fleurs --max_steps 50000

# Or scale directly to Small on FLEURS
python scripts/train.py --profile small-fleurs
```

## Phase 4: Scale Up (Week 6-10) ✅ CODE READY
- [x] Small model configuration defined (55M params)
- [x] LibriSpeech 960h dataset loader implemented (auto-concatenates splits)
- [x] Common Voice dataset loader implemented
- [x] Training profiles defined: tiny-fleurs, small-fleurs, small-full
- [x] Speed perturbation + noise augmentation implemented
- [ ] **TODO: Run training** with `python scripts/train.py --profile small-full`
- [ ] Target: WER < 10% on test-clean

## Phase 5: Optimization & Deployment (Week 10+) ✅ CODE READY
- [x] Streaming/chunked inference for long audio (`StreamingTranscriber`)
- [x] Word-level & segment-level timestamp generation (`TimestampGenerator`)
- [x] torch.compile optimization (encoder)
- [x] INT8 dynamic quantization for CPU deployment
- [x] Full CLI with multiple output formats (text, JSON, SRT, VTT)
- [x] REST API server with FastAPI (transcribe, streaming, timestamps)
- [x] Package for distribution (setup.py, requirements.txt, entry points)

---

## Available Training Profiles

| Profile | Model | Datasets | Steps | Estimated Time |
|---------|-------|----------|-------|----------------|
| `tiny-fleurs` | Tiny (10M) | FLEURS NL+EN | 50K | ~2-4 hours (GPU) |
| `small-fleurs` | Small (55M) | FLEURS NL+EN | 100K | ~8-12 hours (GPU) |
| `small-full` | Small (55M) | FLEURS + LibriSpeech + CV | 200K | ~24-48 hours (GPU) |

## CLI Quick Reference

```bash
# Train
python scripts/train.py --profile tiny-fleurs
python scripts/train.py --profile small-full --resume_from checkpoints/checkpoint_step_50000.pt

# Evaluate
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --language nl
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --language en --beam_size 5

# Transcribe
python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio file.wav
python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio file.wav --streaming
python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio file.wav --timestamps --format srt
python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio_dir ./files/ --format json --output results.json

# API Server
python scripts/api_server.py --checkpoint checkpoints/best_model.pt --port 8000
```

---

## Key Checkpoints to Monitor During Training

| Metric | After 1K steps | After 10K steps | After 50K steps |
|--------|----------------|-----------------|-----------------|
| Train Loss | < 8.0 | < 4.0 | < 2.0 |
| Val Loss | < 8.5 | < 4.5 | < 2.5 |
| WER | > 90% (normal) | < 50% | < 25% |

If train loss doesn't decrease in the first 1K steps, something is broken in the pipeline.

---

## Common Pitfalls and Solutions

| Problem | Symptom | Fix |
|---------|---------|-----|
| Attention not learning | Loss stuck > 6.0 | Check positional encoding, reduce LR |
| Gradient explosion | NaN loss | Add gradient clipping, reduce LR |
| Overfitting | Val loss diverges from train | Add dropout, SpecAugment, more data |
| Slow convergence | Loss decreases very slowly | Add CTC auxiliary loss on encoder |
| Repetitive outputs | "the the the the" | Check teacher forcing ratio, add label smoothing |
| Silent audio segments | Model outputs garbage | Add silence detection, `<|blank|>` token |
