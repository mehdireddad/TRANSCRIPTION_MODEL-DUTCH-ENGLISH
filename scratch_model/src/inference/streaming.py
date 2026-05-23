"""Streaming/chunked inference for transcribing long audio files.

Splits long audio into overlapping chunks, transcribes each, then merges results.
"""

from typing import List, Tuple

import torch
import torchaudio

from src.data.preprocessing import AudioPreprocessor
from src.data.tokenizer import STTTokenizer
from src.model.stt_model import SpeechToTextModel
from src.inference.beam_search import beam_search_decode


class StreamingTranscriber:
    """Transcribes audio of arbitrary length by processing overlapping chunks.

    Audio is split into chunks of `chunk_seconds` with `overlap_seconds` overlap.
    Each chunk is transcribed independently, then results are merged by removing
    duplicate text at chunk boundaries.
    """

    def __init__(
        self,
        model: SpeechToTextModel,
        tokenizer: STTTokenizer,
        preprocessor: AudioPreprocessor,
        device: str = None,
        chunk_seconds: float = 25.0,
        overlap_seconds: float = 5.0,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.preprocessor = preprocessor
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.sample_rate = preprocessor.sample_rate

    def _split_audio(self, waveform: torch.Tensor) -> List[Tuple[torch.Tensor, float]]:
        """Split waveform into overlapping chunks.

        Returns:
            List of (chunk_waveform, start_time_seconds) tuples.
        """
        total_samples = waveform.shape[-1]
        chunk_samples = int(self.chunk_seconds * self.sample_rate)
        overlap_samples = int(self.overlap_seconds * self.sample_rate)
        step_samples = chunk_samples - overlap_samples

        chunks = []
        start = 0
        while start < total_samples:
            end = min(start + chunk_samples, total_samples)
            chunk = waveform[..., start:end]
            start_time = start / self.sample_rate
            chunks.append((chunk, start_time))
            if end >= total_samples:
                break
            start += step_samples

        return chunks

    @torch.no_grad()
    def _transcribe_chunk(
        self,
        chunk: torch.Tensor,
        language: str = "nl",
        beam_size: int = 1,
    ) -> str:
        """Transcribe a single audio chunk."""
        if chunk.dim() == 1:
            chunk = chunk.unsqueeze(0)

        mel = self.preprocessor(chunk).unsqueeze(0).to(self.device)
        mel_lengths = torch.tensor([mel.shape[2]], device=self.device)

        encoder_out, encoder_lengths, encoder_padding_mask = self.model.encoder(
            mel, mel_lengths
        )

        lang_id = (
            self.tokenizer.lang_nl_id if language == "nl" else self.tokenizer.lang_en_id
        )
        bos_seq = [self.tokenizer.bos_id, lang_id]

        if beam_size <= 1:
            generated = list(bos_seq)
            for _ in range(446):
                decoder_input = torch.tensor(
                    [generated], dtype=torch.long, device=self.device
                )
                logits = self.model.decoder(
                    decoder_input, encoder_out,
                    encoder_padding_mask=encoder_padding_mask,
                )
                next_token = logits[0, -1].argmax().item()
                generated.append(next_token)
                if next_token == self.tokenizer.eos_id:
                    break
            pred_ids = generated
        else:
            pred_ids = beam_search_decode(
                self.model, encoder_out, encoder_padding_mask,
                bos_id=self.tokenizer.bos_id, eos_id=self.tokenizer.eos_id,
                beam_size=beam_size,
            )

        return self.tokenizer.decode(pred_ids).strip()

    def _merge_texts(self, texts: List[str]) -> str:
        """Merge overlapping chunk transcriptions by removing duplicate words at boundaries."""
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]

        merged = texts[0]

        for i in range(1, len(texts)):
            current = texts[i]
            if not current:
                continue
            if not merged:
                merged = current
                continue

            prev_words = merged.split()
            curr_words = current.split()

            # Find the best overlap: try matching the last N words of prev
            # with the first N words of current
            best_overlap = 0
            max_check = min(len(prev_words), len(curr_words), 20)

            for overlap_len in range(1, max_check + 1):
                prev_tail = prev_words[-overlap_len:]
                curr_head = curr_words[:overlap_len]
                if prev_tail == curr_head:
                    best_overlap = overlap_len

            if best_overlap > 0:
                merged = merged + " " + " ".join(curr_words[best_overlap:])
            else:
                merged = merged + " " + current

        return merged.strip()

    @torch.no_grad()
    def transcribe(
        self,
        audio_path: str,
        language: str = "nl",
        beam_size: int = 1,
    ) -> str:
        """Transcribe an audio file of any length.

        Args:
            audio_path: Path to audio file.
            language: "nl" or "en".
            beam_size: Beam size for decoding.

        Returns:
            Full transcription text.
        """
        waveform = self.preprocessor.load_audio(audio_path)
        duration = waveform.shape[-1] / self.sample_rate

        # Short audio: transcribe directly
        if duration <= self.chunk_seconds:
            return self._transcribe_chunk(waveform, language, beam_size)

        # Long audio: chunk and merge
        chunks = self._split_audio(waveform)
        texts = []
        for chunk_wav, start_time in chunks:
            text = self._transcribe_chunk(chunk_wav, language, beam_size)
            texts.append(text)

        return self._merge_texts(texts)

    @torch.no_grad()
    def transcribe_with_segments(
        self,
        audio_path: str,
        language: str = "nl",
        beam_size: int = 1,
    ) -> List[dict]:
        """Transcribe and return per-chunk segments with timestamps.

        Returns:
            List of dicts with "start", "end", "text" keys.
        """
        waveform = self.preprocessor.load_audio(audio_path)
        chunks = self._split_audio(waveform)
        segments = []

        for chunk_wav, start_time in chunks:
            chunk_duration = chunk_wav.shape[-1] / self.sample_rate
            text = self._transcribe_chunk(chunk_wav, language, beam_size)
            if text:
                segments.append({
                    "start": round(start_time, 2),
                    "end": round(start_time + chunk_duration, 2),
                    "text": text,
                })

        return segments
