# Speech-to-Text (STT) Model Architecture

## 1. High-Level Overview

```
Audio Input --> Preprocessing --> Feature Extraction --> Encoder --> Decoder --> Text Output
                                      |                    |            |
                                  Mel Spectrogram    Transformer   Autoregressive
                                  / Log-Mel           Blocks       Token Generation
```

---

## 2. Model Architecture: Encoder-Decoder Transformer

We follow the proven encoder-decoder transformer architecture (similar to Whisper/Conformer), adapted for building from scratch.

### 2.1 Audio Preprocessing Pipeline

```
Raw Audio (.wav/.mp3/.flac)
    |
    v
Resampling (target: 16kHz, mono)
    |
    v
Normalization (peak normalization to [-1, 1])
    |
    v
Pre-emphasis filter (coefficient = 0.97)
    |
    v
Framing (window_size=25ms, hop_size=10ms)
    |
    v
Windowing (Hann window)
    |
    v
Short-Time Fourier Transform (STFT)
    |
    v
Mel Filterbank (n_mels=80, fmin=0, fmax=8000)
    |
    v
Log-Mel Spectrogram (shape: [T, 80])
    |
    v
Feature Normalization (per-channel mean/variance)
```

### 2.2 Encoder (Audio Encoder)

The encoder processes the mel spectrogram and produces a sequence of hidden representations.

```
Log-Mel Spectrogram [T, 80]
    |
    v
Conv1D Subsampling Block:
    - Conv1D(80 -> d_model, kernel=3, stride=2, padding=1) + GELU
    - Conv1D(d_model -> d_model, kernel=3, stride=2, padding=1) + GELU
    (reduces time dimension by 4x)
    |
    v
Sinusoidal Positional Encoding
    |
    v
N_enc x Transformer Encoder Blocks:
    +---------------------------------------+
    | Multi-Head Self-Attention (causal=No) |
    | LayerNorm (pre-norm)                  |
    | Residual Connection                   |
    |---------------------------------------|
    | Feed-Forward Network:                 |
    |   Linear(d_model -> d_ff) + GELU      |
    |   Dropout                             |
    |   Linear(d_ff -> d_model)             |
    | LayerNorm (pre-norm)                  |
    | Residual Connection                   |
    +---------------------------------------+
    |
    v
Encoder Output [T/4, d_model]
```

### 2.3 Decoder (Text Decoder)

The decoder generates text tokens autoregressively, attending to the encoder output.

```
Token Embedding + Positional Encoding
    |
    v
N_dec x Transformer Decoder Blocks:
    +-------------------------------------------+
    | Masked Multi-Head Self-Attention           |
    | LayerNorm (pre-norm)                       |
    | Residual Connection                        |
    |-------------------------------------------|
    | Multi-Head Cross-Attention (to encoder)    |
    | LayerNorm (pre-norm)                       |
    | Residual Connection                        |
    |-------------------------------------------|
    | Feed-Forward Network:                      |
    |   Linear(d_model -> d_ff) + GELU           |
    |   Dropout                                  |
    |   Linear(d_ff -> d_model)                  |
    | LayerNorm (pre-norm)                       |
    | Residual Connection                        |
    +-------------------------------------------+
    |
    v
Linear Projection (d_model -> vocab_size)
    |
    v
Softmax -> Next Token Prediction
```

---

## 3. Model Configurations (Sizes)

| Parameter         | Tiny       | Small      | Medium     | Large      |
|-------------------|------------|------------|------------|------------|
| d_model           | 256        | 512        | 768        | 1024       |
| n_heads           | 4          | 8          | 12         | 16         |
| d_ff              | 1024       | 2048       | 3072       | 4096       |
| encoder_layers    | 4          | 6          | 12         | 24         |
| decoder_layers    | 4          | 6          | 12         | 24         |
| vocab_size        | 5000       | 10000      | 32000      | 51865      |
| max_audio_len     | 30s        | 30s        | 30s        | 30s        |
| approx_params     | ~10M       | ~80M       | ~300M      | ~1B        |

**Recommendation:** Start with the **Tiny** model to validate the pipeline, then scale up.

---

## 4. Tokenizer

- **Type:** Byte-Pair Encoding (BPE) via SentencePiece or tiktoken
- **Vocab size:** 5,000 (tiny) to 51,865 (large)
- **Special tokens:**
  - `<|startoftranscript|>` - start of generation
  - `<|endoftext|>` - end of transcript
  - `<|pad|>` - padding token
  - `<|blank|>` - silence / no speech
  - `<|timestamp_XX.XX|>` - optional timestamp tokens

---

## 5. Training Strategy

### 5.1 Loss Function
- **Primary:** Cross-Entropy Loss on decoder output tokens
- **Optional:** CTC Loss on encoder output (hybrid CTC/Attention for faster convergence)

### 5.2 Optimizer
- AdamW (weight_decay=0.01)
- Learning rate: warmup to peak LR, then cosine decay
  - Peak LR: 1e-3 (tiny) / 3e-4 (large)
  - Warmup steps: 500-2000

### 5.3 Training Phases
1. **Phase 1 - Small dataset:** Train on a curated, clean dataset (~100-1000h)
2. **Phase 2 - Scale up:** Add noisier, larger datasets
3. **Phase 3 - Fine-tune:** Fine-tune on domain-specific data

### 5.4 Data Augmentation
- SpecAugment (time masking + frequency masking)
- Speed perturbation (0.9x, 1.0x, 1.1x)
- Additive noise injection (SNR 5-20dB)
- Room impulse response simulation

---

## 6. Inference Pipeline

```
Audio File
    |
    v
Preprocessing (resample, mel spectrogram)
    |
    v
Encoder forward pass
    |
    v
Autoregressive Decoding:
    - Greedy decoding (fast)
    - Beam search (beam_size=5, better quality)
    |
    v
Token IDs -> Detokenize -> Text Output
    |
    v
Optional Post-processing:
    - Punctuation restoration
    - Capitalization
    - Timestamp alignment
```

---

## 7. Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **WER** (Word Error Rate) | Primary metric: (S+D+I)/N |
| **CER** (Character Error Rate) | Character-level accuracy |
| **RTF** (Real-Time Factor) | Inference speed: processing_time / audio_duration |
| **BLEU** | Optional, for translation tasks |

---

## 8. Project Directory Structure

```
TRANSCRIPTION-MODEL/
|-- architecture_STTMODEL/      # This folder (docs)
|-- src/
|   |-- config/
|   |   |-- model_config.py     # Model hyperparameters
|   |   |-- train_config.py     # Training hyperparameters
|   |-- data/
|   |   |-- dataset.py          # Dataset class (audio + transcript loading)
|   |   |-- preprocessing.py    # Audio preprocessing (mel spectrogram)
|   |   |-- augmentation.py     # SpecAugment, noise injection
|   |   |-- tokenizer.py        # BPE tokenizer wrapper
|   |-- model/
|   |   |-- encoder.py          # Audio encoder (conv + transformer)
|   |   |-- decoder.py          # Text decoder (transformer)
|   |   |-- attention.py        # Multi-head attention implementation
|   |   |-- stt_model.py        # Full encoder-decoder model
|   |   |-- positional.py       # Positional encoding
|   |-- training/
|   |   |-- trainer.py          # Training loop
|   |   |-- scheduler.py        # LR scheduler
|   |   |-- losses.py           # CTC + CE loss
|   |-- inference/
|   |   |-- transcriber.py      # Inference / decoding logic
|   |   |-- beam_search.py      # Beam search decoder
|   |-- utils/
|       |-- metrics.py          # WER/CER calculation
|       |-- audio_utils.py      # Audio I/O helpers
|-- data/
|   |-- raw/                    # Raw audio files
|   |-- processed/              # Preprocessed features
|   |-- manifests/              # CSV/JSON mapping audio -> transcript
|-- checkpoints/                # Saved model weights
|-- logs/                       # TensorBoard / training logs
|-- scripts/
|   |-- train.py                # Entry point for training
|   |-- evaluate.py             # Entry point for evaluation
|   |-- transcribe.py           # Entry point for inference
|-- requirements.txt
|-- setup.py
|-- README.md
```
