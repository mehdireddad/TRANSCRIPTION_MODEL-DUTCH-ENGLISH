# Project Requirements

## 1. Python Version

- **Python 3.10+** (recommended: 3.11)

---

## 2. Core Dependencies

### Deep Learning Framework
| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | >= 2.2.0 | Core deep learning framework |
| `torchaudio` | >= 2.2.0 | Audio loading, transforms, mel spectrogram |

### Audio Processing
| Package | Version | Purpose |
|---------|---------|---------|
| `librosa` | >= 0.10.0 | Audio analysis, resampling, feature extraction |
| `soundfile` | >= 0.12.0 | Audio file I/O (WAV, FLAC, OGG) |
| `pydub` | >= 0.25.0 | MP3/other format conversion |
| `ffmpeg` | (system) | Backend for audio format decoding |

### Tokenizer
| Package | Version | Purpose |
|---------|---------|---------|
| `sentencepiece` | >= 0.1.99 | BPE tokenizer training and inference |
| `tiktoken` | >= 0.5.0 | Alternative fast BPE tokenizer |

### Data Handling
| Package | Version | Purpose |
|---------|---------|---------|
| `datasets` | >= 2.16.0 | HuggingFace datasets (LibriSpeech, Common Voice) |
| `pandas` | >= 2.0.0 | Manifest/metadata handling |
| `numpy` | >= 1.24.0 | Numerical operations |

### Training Utilities
| Package | Version | Purpose |
|---------|---------|---------|
| `tensorboard` | >= 2.15.0 | Training visualization |
| `wandb` | >= 0.16.0 | Experiment tracking (optional) |
| `tqdm` | >= 4.66.0 | Progress bars |
| `accelerate` | >= 0.25.0 | Multi-GPU / mixed precision training |

### Evaluation
| Package | Version | Purpose |
|---------|---------|---------|
| `jiwer` | >= 3.0.0 | WER / CER computation |
| `editdistance` | >= 0.6.0 | Levenshtein distance |

### Utilities
| Package | Version | Purpose |
|---------|---------|---------|
| `pyyaml` | >= 6.0 | Config file parsing |
| `omegaconf` | >= 2.3.0 | Hierarchical config management |
| `rich` | >= 13.0.0 | Pretty terminal output |

---

## 3. Hardware Requirements

### Minimum (Tiny model, small dataset)
- **GPU:** 1x NVIDIA GPU with 8GB+ VRAM (RTX 3060 / RTX 4060)
- **RAM:** 16GB
- **Storage:** 50GB free (for datasets + checkpoints)
- **CPU:** 4+ cores

### Recommended (Medium model, large dataset)
- **GPU:** 1x NVIDIA GPU with 24GB+ VRAM (RTX 3090 / RTX 4090 / A5000)
- **RAM:** 32GB+
- **Storage:** 500GB+ SSD
- **CPU:** 8+ cores

### Large-Scale (Large model)
- **GPU:** 4x A100 40GB or equivalent
- **RAM:** 128GB+
- **Storage:** 2TB+ NVMe SSD

---

## 4. Datasets

### Recommended Training Datasets (English)

| Dataset | Hours | Source | License |
|---------|-------|--------|---------|
| **LibriSpeech** | 960h | Read audiobooks | CC BY 4.0 |
| **Common Voice** | 2000h+ | Crowdsourced | CC-0 |
| **GigaSpeech** | 10,000h | Audiobooks, podcasts, YouTube | Apache 2.0 |
| **People's Speech** | 30,000h+ | Diverse sources | CC-BY-SA |
| **VoxPopuli** | 400h+ | EU Parliament | CC-0 |

### Getting Started Dataset
- **LibriSpeech clean-100**: 100 hours, very clean, perfect for initial training
- Download: `datasets` library or directly from openslr.org

### Multilingual (optional, for later)
| Dataset | Languages | Hours |
|---------|-----------|-------|
| **Common Voice** | 100+ | varies |
| **FLEURS** | 102 | ~12h each |
| **MLS** | 8 | 50,000h total |

---

## 5. requirements.txt

```
torch>=2.2.0
torchaudio>=2.2.0
librosa>=0.10.0
soundfile>=0.12.0
pydub>=0.25.0
sentencepiece>=0.1.99
datasets>=2.16.0
pandas>=2.0.0
numpy>=1.24.0
tensorboard>=2.15.0
tqdm>=4.66.0
accelerate>=0.25.0
jiwer>=3.0.0
editdistance>=0.6.0
pyyaml>=6.0
omegaconf>=2.3.0
rich>=13.0.0
```

---

## 6. System Dependencies

```bash
# FFmpeg (required for audio format support)
# Windows (via chocolatey):
choco install ffmpeg

# Or download from: https://ffmpeg.org/download.html
# And add to PATH

# CUDA Toolkit (must match PyTorch CUDA version)
# Recommended: CUDA 12.1+
# Download from: https://developer.nvidia.com/cuda-toolkit
```

---

## 7. Environment Setup Steps

```bash
# 1. Create virtual environment
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash

# 2. Install PyTorch with CUDA (check https://pytorch.org for exact command)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Verify GPU is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"

# 5. Download starter dataset
python -c "from datasets import load_dataset; ds = load_dataset('librispeech_asr', 'clean', split='train.100')"
```

---

## 8. Development Tools (Optional but Recommended)

| Tool | Purpose |
|------|---------|
| `ruff` | Fast Python linter |
| `pytest` | Unit testing |
| `black` | Code formatting |
| `pre-commit` | Git hooks for code quality |
| `jupyter` | Notebooks for experimentation |
