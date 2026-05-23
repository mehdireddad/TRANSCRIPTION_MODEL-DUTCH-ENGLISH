"""Word-level timestamp generation using decoder cross-attention weights.

Extracts cross-attention weights during decoding to align each output token
with a position in the audio encoder output, then converts encoder positions
to time offsets.
"""

from typing import List, Tuple

import torch
import torch.nn.functional as F

from src.model.stt_model import SpeechToTextModel
from src.data.preprocessing import AudioPreprocessor
from src.data.tokenizer import STTTokenizer, SPECIAL_TOKENS


class TimestampGenerator:
    """Generates word-level timestamps by analyzing cross-attention weights.

    The decoder's cross-attention maps each output token to encoder time frames.
    By extracting the peak attention position per token and mapping it to seconds,
    we get approximate timestamps for each token/word.
    """

    def __init__(
        self,
        model: SpeechToTextModel,
        tokenizer: STTTokenizer,
        preprocessor: AudioPreprocessor,
        device: str = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.preprocessor = preprocessor

        # Compute time resolution: each encoder frame = hop_length * 4 / sample_rate seconds
        # (4x downsampling from conv subsampling)
        self.frame_duration = (preprocessor.hop_length * 4) / preprocessor.sample_rate
        self._special_ids = set(SPECIAL_TOKENS.values())

        # Hook storage
        self._cross_attn_weights = []
        self._hooks = []

    def _register_hooks(self):
        """Register forward hooks on decoder cross-attention layers to capture weights."""
        self._cross_attn_weights = []
        self._hooks = []

        for layer in self.model.decoder.layers:
            def make_hook(layer_ref):
                def hook_fn(module, input, output):
                    # We need to capture the attention weights from the cross_attn
                    # Since our MultiHeadAttention doesn't return weights by default,
                    # we'll compute them from the query/key projections
                    pass
                return hook_fn
            h = layer.cross_attn.register_forward_hook(make_hook(layer))
            self._hooks.append(h)

    def _remove_hooks(self):
        """Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._cross_attn_weights = []

    @torch.no_grad()
    def _greedy_decode_with_attention(
        self,
        encoder_out: torch.Tensor,
        encoder_padding_mask: torch.Tensor,
        bos_sequence: list,
        max_length: int = 448,
    ) -> Tuple[List[int], torch.Tensor]:
        """Greedy decode while collecting cross-attention weights.

        Returns:
            token_ids: List of generated token IDs.
            attn_weights: [num_tokens, encoder_time] averaged cross-attention weights.
        """
        generated = list(bos_sequence)
        all_attn_weights = []

        for _ in range(max_length - len(bos_sequence)):
            decoder_input = torch.tensor(
                [generated], dtype=torch.long, device=self.device
            )

            # Get token embeddings and run through decoder manually to extract attention
            S = decoder_input.shape[1]
            x = self.model.decoder.token_embedding(decoder_input)
            x = self.model.decoder.pos_encoding(x)

            from src.model.attention import generate_causal_mask
            causal_mask = generate_causal_mask(S, device=self.device)

            last_layer_attn = None
            for layer in self.model.decoder.layers:
                # Masked self-attention
                residual = x
                x_norm = layer.norm1(x)
                x = residual + layer.self_attn(x_norm, x_norm, x_norm, mask=causal_mask)

                # Cross-attention - compute weights explicitly
                residual = x
                x_norm = layer.norm2(x)

                # Get Q, K, V for cross-attention
                q = layer.cross_attn.w_q(x_norm)
                k = layer.cross_attn.w_k(encoder_out)
                v = layer.cross_attn.w_v(encoder_out)

                B, T_q, _ = q.shape
                T_k = k.shape[1]
                n_heads = layer.cross_attn.n_heads
                d_k = layer.cross_attn.d_k

                Q = q.view(B, T_q, n_heads, d_k).transpose(1, 2)
                K = k.view(B, T_k, n_heads, d_k).transpose(1, 2)
                V = v.view(B, T_k, n_heads, d_k).transpose(1, 2)

                scores = torch.matmul(Q, K.transpose(-2, -1)) / layer.cross_attn.scale

                if encoder_padding_mask is not None:
                    kpm = encoder_padding_mask.unsqueeze(1).unsqueeze(2)
                    scores = scores.masked_fill(kpm, float("-inf"))

                attn_weights = F.softmax(scores, dim=-1)
                last_layer_attn = attn_weights  # [1, n_heads, S, T_enc]

                context = torch.matmul(attn_weights, V)
                context = context.transpose(1, 2).contiguous().view(B, T_q, -1)
                x = residual + layer.cross_attn.w_o(context)

                # Feed-forward
                residual = x
                x_norm = layer.norm3(x)
                x = residual + layer.ff(x_norm)

            x = self.model.decoder.final_norm(x)
            logits = self.model.decoder.output_proj(x)

            next_token = logits[0, -1].argmax().item()
            generated.append(next_token)

            # Save attention for the last generated token (last position in sequence)
            # Average across heads: [T_enc]
            if last_layer_attn is not None:
                token_attn = last_layer_attn[0, :, -1, :].mean(dim=0)  # [T_enc]
                all_attn_weights.append(token_attn)

            if next_token == self.tokenizer.eos_id:
                break

        if all_attn_weights:
            attn_matrix = torch.stack(all_attn_weights, dim=0)  # [num_new_tokens, T_enc]
        else:
            attn_matrix = torch.empty(0, encoder_out.shape[1])

        return generated, attn_matrix

    @torch.no_grad()
    def generate_timestamps(
        self,
        audio_path: str,
        language: str = "nl",
    ) -> List[dict]:
        """Transcribe audio and generate word-level timestamps.

        Args:
            audio_path: Path to audio file.
            language: "nl" or "en".

        Returns:
            List of dicts with "word", "start", "end" keys.
            Times are in seconds.
        """
        # Preprocess
        waveform = self.preprocessor.load_audio(audio_path)
        mel = self.preprocessor(waveform).unsqueeze(0).to(self.device)
        mel_lengths = torch.tensor([mel.shape[2]], device=self.device)

        # Encode
        encoder_out, encoder_lengths, encoder_padding_mask = self.model.encoder(
            mel, mel_lengths
        )

        # Decode with attention extraction
        lang_id = (
            self.tokenizer.lang_nl_id if language == "nl" else self.tokenizer.lang_en_id
        )
        bos_seq = [self.tokenizer.bos_id, lang_id]

        token_ids, attn_matrix = self._greedy_decode_with_attention(
            encoder_out, encoder_padding_mask, bos_seq
        )

        # Map tokens to timestamps
        # token_ids includes BOS and lang tag at start; attn_matrix starts from
        # the first token generated after bos_seq
        # So attn_matrix[i] corresponds to token_ids[len(bos_seq) + i]

        words_with_times = []
        current_word_tokens = []
        current_word_start_frame = None
        current_word_end_frame = None

        for i, attn_row in enumerate(attn_matrix):
            token_idx = len(bos_seq) + i
            if token_idx >= len(token_ids):
                break

            tid = token_ids[token_idx]

            # Skip special tokens
            if tid in self._special_ids:
                continue

            # Get the peak attention frame for this token
            peak_frame = attn_row.argmax().item()

            # Get the token text
            token_text = self.tokenizer.sp.IdToPiece(tid)

            # SentencePiece uses ▁ (U+2581) to mark word boundaries
            is_word_start = token_text.startswith("▁") or token_text.startswith(" ")

            if is_word_start and current_word_tokens:
                # Flush previous word
                word_text = self.tokenizer.sp.Decode(current_word_tokens)
                if word_text.strip():
                    words_with_times.append({
                        "word": word_text.strip(),
                        "start": round(current_word_start_frame * self.frame_duration, 3),
                        "end": round((current_word_end_frame + 1) * self.frame_duration, 3),
                    })
                current_word_tokens = []
                current_word_start_frame = peak_frame
                current_word_end_frame = peak_frame

            current_word_tokens.append(tid)
            if current_word_start_frame is None:
                current_word_start_frame = peak_frame
            current_word_end_frame = max(current_word_end_frame or 0, peak_frame)

        # Flush last word
        if current_word_tokens:
            word_text = self.tokenizer.sp.Decode(current_word_tokens)
            if word_text.strip():
                words_with_times.append({
                    "word": word_text.strip(),
                    "start": round(current_word_start_frame * self.frame_duration, 3),
                    "end": round((current_word_end_frame + 1) * self.frame_duration, 3),
                })

        return words_with_times

    @torch.no_grad()
    def generate_segment_timestamps(
        self,
        audio_path: str,
        language: str = "nl",
        segment_pause_threshold: float = 0.5,
    ) -> List[dict]:
        """Generate sentence/segment-level timestamps.

        Groups words into segments based on time gaps between consecutive words.

        Args:
            audio_path: Path to audio file.
            language: "nl" or "en".
            segment_pause_threshold: Minimum gap in seconds to start a new segment.

        Returns:
            List of dicts with "text", "start", "end" keys.
        """
        words = self.generate_timestamps(audio_path, language)
        if not words:
            return []

        segments = []
        current_segment_words = [words[0]]

        for i in range(1, len(words)):
            gap = words[i]["start"] - words[i - 1]["end"]
            if gap >= segment_pause_threshold:
                # Flush segment
                text = " ".join(w["word"] for w in current_segment_words)
                segments.append({
                    "text": text,
                    "start": current_segment_words[0]["start"],
                    "end": current_segment_words[-1]["end"],
                })
                current_segment_words = [words[i]]
            else:
                current_segment_words.append(words[i])

        # Flush last segment
        if current_segment_words:
            text = " ".join(w["word"] for w in current_segment_words)
            segments.append({
                "text": text,
                "start": current_segment_words[0]["start"],
                "end": current_segment_words[-1]["end"],
            })

        return segments
