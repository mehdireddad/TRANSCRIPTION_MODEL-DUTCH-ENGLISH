"""End-to-end smoke test for the STT model pipeline.

Tests: model creation, forward pass, loss computation, greedy decoding, metrics.
Uses synthetic data - no dataset download required.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print()

# ============================================================
# TEST 1: Model creation and parameter count
# ============================================================
print("=" * 60)
print("TEST 1: Model creation")
print("=" * 60)

from src.config.model_config import TINY_CONFIG, ModelConfig
from src.model.stt_model import SpeechToTextModel

config = TINY_CONFIG
model = SpeechToTextModel.from_config(config, use_ctc=True)
n_params = model.count_parameters()
print(f"  Model config: d_model={config.d_model}, layers={config.encoder_layers}enc/{config.decoder_layers}dec")
print(f"  Total parameters: {n_params:,}")
print(f"  PASS\n")

# ============================================================
# TEST 2: Forward pass with dummy data
# ============================================================
print("=" * 60)
print("TEST 2: Forward pass (dummy data)")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

batch_size = 2
n_mels = 80
audio_frames = 500  # ~5 seconds of audio
seq_len = 30        # 30 tokens

mel = torch.randn(batch_size, n_mels, audio_frames, device=device)
mel_lengths = torch.tensor([audio_frames, audio_frames - 100], device=device)
token_ids = torch.randint(3, config.vocab_size, (batch_size, seq_len), device=device)
token_ids[:, 0] = 1   # BOS
token_ids[:, 1] = 4    # <nl> language tag
token_ids[:, -1] = 2   # EOS
token_lengths = torch.tensor([seq_len, seq_len - 5], device=device)

model.train()
outputs = model(mel, mel_lengths, token_ids, token_lengths)

print(f"  Input mel shape:       {mel.shape}")
print(f"  Input token_ids shape: {token_ids.shape}")
print(f"  Output logits shape:   {outputs['logits'].shape}")
print(f"  CTC logits shape:      {outputs['ctc_logits'].shape}")
print(f"  Encoder lengths:       {outputs['encoder_lengths'].tolist()}")
print(f"  PASS\n")

# ============================================================
# TEST 3: Loss computation
# ============================================================
print("=" * 60)
print("TEST 3: Loss computation (CE + CTC)")
print("=" * 60)

from src.training.losses import STTLoss

criterion = STTLoss(
    vocab_size=config.vocab_size,
    pad_id=0,
    blank_id=6,
    label_smoothing=0.1,
    ctc_weight=0.3,
    use_ctc=True,
)

loss_dict = criterion(
    logits=outputs["logits"],
    targets=token_ids,
    target_lengths=token_lengths,
    ctc_logits=outputs["ctc_logits"],
    encoder_lengths=outputs["encoder_lengths"],
)

print(f"  Total loss: {loss_dict['loss'].item():.4f}")
print(f"  CE loss:    {loss_dict['ce_loss'].item():.4f}")
print(f"  CTC loss:   {loss_dict['ctc_loss'].item():.4f}")
assert not torch.isnan(loss_dict["loss"]), "Loss is NaN!"
assert not torch.isinf(loss_dict["loss"]), "Loss is Inf!"
print(f"  PASS\n")

# ============================================================
# TEST 4: Backward pass (gradient flow)
# ============================================================
print("=" * 60)
print("TEST 4: Backward pass (gradient flow)")
print("=" * 60)

loss_dict["loss"].backward()

has_grad = 0
no_grad = 0
for name, param in model.named_parameters():
    if param.requires_grad:
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_grad += 1
        else:
            no_grad += 1

print(f"  Parameters with gradients: {has_grad}")
print(f"  Parameters without grads:  {no_grad}")
assert has_grad > 0, "No gradients flowing!"
print(f"  PASS\n")

# ============================================================
# TEST 5: Greedy decoding (inference)
# ============================================================
print("=" * 60)
print("TEST 5: Greedy decoding (inference)")
print("=" * 60)

model.eval()
with torch.no_grad():
    # Encode a single example
    single_mel = mel[:1]
    single_mel_lengths = mel_lengths[:1]

    encoder_out, encoder_lengths, encoder_padding_mask = model.encoder(
        single_mel, single_mel_lengths
    )

    # Greedy decode
    generated = [1, 4]  # BOS, <nl>
    for step in range(20):
        decoder_input = torch.tensor([generated], dtype=torch.long, device=device)
        logits = model.decoder(
            decoder_input, encoder_out, encoder_padding_mask=encoder_padding_mask
        )
        next_token = logits[0, -1].argmax().item()
        generated.append(next_token)
        if next_token == 2:  # EOS
            break

print(f"  Generated token IDs ({len(generated)} tokens): {generated}")
print(f"  PASS\n")

# ============================================================
# TEST 6: Audio preprocessing
# ============================================================
print("=" * 60)
print("TEST 6: Audio preprocessing (synthetic waveform)")
print("=" * 60)

from src.data.preprocessing import AudioPreprocessor, pad_or_trim_mel

preprocessor = AudioPreprocessor(sample_rate=16000, n_mels=80)

# Create synthetic audio (1 second of sine wave at 440Hz)
duration = 2.0
sample_rate = 16000
t = torch.linspace(0, duration, int(sample_rate * duration))
waveform = (0.5 * torch.sin(2 * 3.14159 * 440 * t)).unsqueeze(0)

mel_spec = preprocessor(waveform)
print(f"  Waveform shape:  {waveform.shape}")
print(f"  Mel spec shape:  {mel_spec.shape} (n_mels={mel_spec.shape[0]}, frames={mel_spec.shape[1]})")

# Pad/trim test
padded = pad_or_trim_mel(mel_spec, 300)
print(f"  Padded to 300:   {padded.shape}")
trimmed = pad_or_trim_mel(mel_spec, 50)
print(f"  Trimmed to 50:   {trimmed.shape}")
print(f"  PASS\n")

# ============================================================
# TEST 7: SpecAugment
# ============================================================
print("=" * 60)
print("TEST 7: SpecAugment data augmentation")
print("=" * 60)

from src.data.augmentation import SpecAugment

spec_aug = SpecAugment(freq_mask_param=15, time_mask_param=20, n_freq_masks=2, n_time_masks=2)
augmented = spec_aug(mel_spec)
n_zeros_orig = (mel_spec == 0).sum().item()
n_zeros_aug = (augmented == 0).sum().item()
print(f"  Original zeros:  {n_zeros_orig}")
print(f"  Augmented zeros: {n_zeros_aug}")
print(f"  Masking applied: {n_zeros_aug > n_zeros_orig}")
print(f"  PASS\n")

# ============================================================
# TEST 8: WER / CER metrics
# ============================================================
print("=" * 60)
print("TEST 8: WER / CER metrics")
print("=" * 60)

from src.utils.metrics import compute_wer, compute_cer

references = [
    "dit is een test van het model",
    "goedemorgen hoe gaat het",
    "the quick brown fox jumps over the lazy dog",
]
hypotheses = [
    "dit is een test van het model",      # perfect match
    "goedemorgen hoe gaat",                # 1 deletion
    "the quick brown cat jumps over a lazy dog",  # 2 errors
]

wer = compute_wer(references, hypotheses)
cer = compute_cer(references, hypotheses)
print(f"  WER: {wer:.2f}%")
print(f"  CER: {cer:.2f}%")
assert 0 < wer < 100, f"WER out of range: {wer}"
print(f"  PASS\n")

# ============================================================
# TEST 9: LR Scheduler
# ============================================================
print("=" * 60)
print("TEST 9: Learning rate scheduler")
print("=" * 60)

from src.training.scheduler import get_scheduler

dummy_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = get_scheduler("cosine", dummy_optimizer, warmup_steps=100, total_steps=1000)

lrs = []
for i in range(1000):
    scheduler.step()
    lrs.append(scheduler.get_last_lr()[0])

print(f"  LR at step 0:    {lrs[0]:.6f}")
print(f"  LR at step 100:  {lrs[99]:.6f} (peak)")
print(f"  LR at step 500:  {lrs[499]:.6f}")
print(f"  LR at step 999:  {lrs[998]:.6f}")
assert lrs[99] > lrs[998], "LR should decay after warmup"
print(f"  PASS\n")

# ============================================================
# SUMMARY
# ============================================================
print("=" * 60)
print("ALL 9 TESTS PASSED!")
print("=" * 60)
print(f"\nModel is ready for training.")
print(f"  Device: {device}")
print(f"  Parameters: {n_params:,}")
print(f"  To start training: python scripts/train.py")
