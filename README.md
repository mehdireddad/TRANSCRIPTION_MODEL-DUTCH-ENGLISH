# Speech-to-Text Transcription Model — Dutch & English

A bilingual Speech-to-Text (STT) system built from scratch using an encoder-decoder Transformer architecture in PyTorch, with an additional fine-tuned OpenAI Whisper model for Dutch transcription. Designed for transcribing telephone conversations in Dutch and English.

---

## Project Overview

This project implements two complementary approaches to speech recognition:

1. **Custom STT Model** (`scratch_model/`) — A from-scratch encoder-decoder Transformer trained on FLEURS and Dutch call recordings
2. **Fine-tuned Whisper** (`model_wsp_dutch/`) — OpenAI's Whisper-small model fine-tuned on domain-specific Dutch telephone data

Both models target real-world Dutch telephone conversation transcription, with English as a secondary language.

---

## Architecture

### Custom Model (Encoder-Decoder Transformer)

```
Audio Input (WAV/MP3/FLAC)
    │
    ▼
┌──────────────────────────┐
│   Audio Preprocessing    │  16kHz resampling → 80-band log-mel spectrogram
│   (25ms window, 10ms hop)│  + normalization
└──────────┬───────────────┘
           ▼
┌──────────────────────────┐
│   Convolutional           │  2× Conv1d layers (stride=2 each)
│   Subsampling (4×)        │  → 4× temporal downsampling
└──────────┬───────────────┘
           ▼
┌──────────────────────────┐
│   Sinusoidal Positional  │
│   Encoding               │
└──────────┬───────────────┘
           ▼
┌──────────────────────────┐
│   Transformer Encoder    │  N layers × {Multi-Head Self-Attention
│                          │              + Feed-Forward Network
│                          │              + LayerNorm + Dropout}
└──────────┬───────────────┘
           ▼
    Encoder Output [T/4, d_model]
           │
           ▼
┌──────────────────────────┐
│   Transformer Decoder    │  N layers × {Causal Self-Attention
│   (Autoregressive)       │              + Cross-Attention (to encoder)
│                          │              + Feed-Forward Network
│                          │              + LayerNorm + Dropout}
└──────────┬───────────────┘
           ▼
┌──────────────────────────┐
│   Linear Projection      │  → Vocabulary logits
│   + Softmax              │
└──────────┬───────────────┘
           ▼
┌──────────────────────────┐
│   BPE Detokenization     │  SentencePiece BPE → Text output
└──────────────────────────┘
```

### Model Configurations

| Config     | d_model | Heads | Enc/Dec Layers | FFN dim | Vocab  | Parameters |
|------------|---------|-------|----------------|---------|--------|------------|
| **Tiny**   | 256     | 4     | 4              | 1,024   | 5,000  | ~10M       |
| **Small**  | 512     | 8     | 6              | 2,048   | 10,000 | ~55M       |
| **Medium** | 768     | 12    | 12             | 3,072   | 32,000 | ~150M      |
| **Large**  | 1,024   | 16    | 24             | 4,096   | 51,865 | ~1B        |

Currently trained: **Tiny** configuration on FLEURS (Dutch + English) + domain-specific Dutch telephone recordings.

---

## Training Pipeline

### Loss Function

Hybrid CTC + Cross-Entropy loss:

```
L = (1 - λ) × CrossEntropy(decoder) + λ × CTC(encoder)
```

With `λ = 0.3` (CTC weight), label smoothing = 0.1.

### Optimizer & Scheduler

- **Optimizer**: AdamW (β₁=0.9, β₂=0.98, ε=1e-9, weight_decay=0.01)
- **Scheduler**: Cosine annealing with linear warmup
- **Mixed precision**: FP16 / BF16 via PyTorch AMP
- **Gradient clipping**: max_norm = 1.0

### Data Augmentation

- **SpecAugment**: Frequency masking (2 masks) + Time masking (5 masks)
- **Speed perturbation**: 0.9×, 1.0×, 1.1×
- **Noise injection**: SNR 5–20 dB (optional)

### Training Profiles

| Profile             | Model | Datasets                        | Batch | Steps | Learning Rate |
|---------------------|-------|---------------------------------|-------|-------|---------------|
| `tiny-fleurs`       | Tiny  | FLEURS (NL + EN)                | 16    | 50K   | 3e-4          |
| `small-fleurs`      | Small | FLEURS (NL + EN)                | 8     | 100K  | 2e-4          |
| `small-full`        | Small | FLEURS + LibriSpeech + CommonVoice | 8  | 200K  | 2e-4          |
| `tiny-fleurs-local` | Tiny  | FLEURS + local Dutch recordings | 16    | 50K   | 3e-4          |

---

## Tokenizer

- **Type**: BPE (Byte-Pair Encoding) via SentencePiece
- **Vocabulary**: 5,000 (Tiny) to 51,865 (Large)
- **Special tokens**: `<pad>`, `<s>` (BOS), `</s>` (EOS), `<nl>` (Dutch), `<en>` (English), `<blank>` (CTC)
- **Max sequence length**: 448 tokens

---

## Inference

- **Greedy decoding**: Fast, single best path
- **Beam search**: Configurable beam width (1–10) with length normalization
- **Streaming**: Chunked inference for audio longer than 30 seconds
- **Timestamps**: Word-level and segment-level timestamp alignment
- **Optimization**: `torch.compile` support + INT8 quantization

---

## Datasets

| Dataset        | Language       | Usage                          |
|----------------|----------------|-------------------------------|
| FLEURS         | Dutch, English | Primary training set           |
| LibriSpeech    | English        | English training (clean-100)   |
| Common Voice   | Dutch, English | Additional training data       |
| Local recordings | Dutch        | 159 telephone call segments (~30 min) from real call center conversations |

---

## Fine-tuned Whisper Model

In addition to the custom model, this project includes a fine-tuned **OpenAI Whisper-small** model (`model_wsp_dutch/`):

- Base model: `openai/whisper-small`
- Fine-tuned on 159 Dutch telephone conversation segments
- Trained for 45 epochs using HuggingFace Transformers
- Produces production-ready Dutch transcription quality

---

## Project Structure

```
├── scratch_model/                 # Custom STT model (from scratch)
│   ├── src/
│   │   ├── config/                # Model & training configurations
│   │   ├── model/                 # Encoder, Decoder, Attention, Positional encoding
│   │   ├── data/                  # Dataset, Preprocessing, Augmentation, Tokenizer
│   │   ├── training/              # Trainer, Loss functions, LR Scheduler
│   │   ├── inference/             # Transcriber, Beam search, Streaming, Timestamps
│   │   └── utils/                 # WER/CER metrics, audio utilities
│   ├── scripts/
│   │   ├── train.py               # Training entry point
│   │   ├── evaluate.py            # Evaluation (WER/CER)
│   │   ├── transcribe.py          # CLI transcription tool
│   │   ├── web_app.py             # Flask web interface
│   │   ├── api_server.py          # FastAPI REST API
│   │   └── prepare_local_data.py  # Data preparation from AWS Transcribe
│   ├── architecture_STTMODEL/     # Architecture docs & training plan
│   ├── tokenizer/                 # Trained BPE tokenizer files
│   ├── notebooks/
│   │   └── train_colab.ipynb      # Google Colab training notebook
│   ├── setup.py
│   └── requirements.txt
│
├── model_wsp_dutch/               # Fine-tuned Whisper model
│   ├── fine_tune.py               # Whisper fine-tuning script
│   └── web_app.py                 # Web interface for Whisper
│
├── data_model_dutch_train/        # Dutch training data
│   └── manifest.csv               # Training manifest (159 entries)
│
└── README.md
```

---

## Installation

### Requirements

- Python 3.10+
- CUDA 12.1+ (GPU recommended, minimum 8GB VRAM)
- FFmpeg

### Setup

```bash
git clone https://github.com/mehdireddad/TRANSCRIPTION_MODEL-DUTCH-ENGLISH.git
cd TRANSCRIPTION_MODEL-DUTCH-ENGLISH

python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install -r scratch_model/requirements.txt
```

---

## Usage

### Train the model

```bash
python scratch_model/scripts/train.py --profile tiny-fleurs
```

### Transcribe audio

```bash
python scratch_model/scripts/transcribe.py --audio path/to/audio.wav --language nl
```

### Launch web interface

```bash
# Custom model
python scratch_model/scripts/web_app.py

# Whisper model
python model_wsp_dutch/web_app.py
```

### Start API server

```bash
python scratch_model/scripts/api_server.py
# POST /transcribe with audio file
```

---

## Evaluation Metrics

- **WER** (Word Error Rate): Primary metric
- **CER** (Character Error Rate): Secondary metric
- **RTF** (Real-Time Factor): Processing speed benchmark

---

## Hardware

| Component | Minimum        | Recommended      |
|-----------|----------------|------------------|
| GPU       | RTX 4050 (6GB) | RTX 4090 (24GB)  |
| RAM       | 16 GB          | 32 GB            |
| Storage   | 50 GB          | 100 GB           |

---

## Tech Stack

- **Framework**: PyTorch + torchaudio
- **Tokenizer**: SentencePiece (BPE)
- **Datasets**: HuggingFace Datasets (FLEURS, LibriSpeech, Common Voice)
- **Web**: Flask (frontend), FastAPI (API)
- **Training**: Mixed precision (AMP), gradient accumulation, cosine LR scheduling
- **Fine-tuning**: HuggingFace Transformers (Whisper)

---

## Author

**Mehdi Reddad**

---

## License

This project is for educational and research purposes.
