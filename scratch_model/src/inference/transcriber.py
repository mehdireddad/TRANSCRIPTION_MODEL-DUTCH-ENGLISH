"""High-level transcription interface for inference."""

import torch
import torch.nn.functional as F

from src.model.stt_model import SpeechToTextModel
from src.data.preprocessing import AudioPreprocessor
from src.data.tokenizer import STTTokenizer
from src.inference.beam_search import beam_search_decode
from src.config.model_config import ModelConfig


class Transcriber:
    """High-level speech-to-text transcription interface.

    Handles audio loading, preprocessing, encoding, decoding, and detokenization.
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

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        tokenizer_path: str,
        model_config: ModelConfig = None,
        device: str = None,
    ) -> "Transcriber":
        """Load a transcriber from a saved checkpoint.

        Args:
            checkpoint_path: Path to model checkpoint (.pt file).
            tokenizer_path: Path to SentencePiece .model file.
            model_config: ModelConfig (if None, loaded from checkpoint).
            device: Target device.

        Returns:
            Transcriber instance ready for inference.
        """
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        if model_config is None:
            config = checkpoint.get("config")
            if config is None:
                raise ValueError("No config found in checkpoint; pass model_config explicitly.")
            # If config is a TrainConfig, we need the model config
            from src.config.model_config import MODEL_CONFIGS
            if hasattr(config, "model_size"):
                model_config = MODEL_CONFIGS[config.model_size]
            else:
                model_config = config

        model = SpeechToTextModel.from_config(model_config, use_ctc=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

        tokenizer = STTTokenizer(tokenizer_path)
        preprocessor = AudioPreprocessor(
            sample_rate=model_config.sample_rate,
            n_mels=model_config.n_mels,
            n_fft=model_config.n_fft,
            hop_length=model_config.hop_length,
            win_length=model_config.win_length,
        )

        return cls(model, tokenizer, preprocessor, device=str(device))

    @torch.no_grad()
    def transcribe(
        self,
        audio_path: str,
        language: str = "nl",
        beam_size: int = 5,
        max_length: int = 448,
    ) -> str:
        """Transcribe an audio file.

        Args:
            audio_path: Path to audio file.
            language: Language code ("nl" for Dutch, "en" for English).
            beam_size: Beam size for decoding (1 = greedy).
            max_length: Maximum output length in tokens.

        Returns:
            Transcribed text string.
        """
        # Load and preprocess
        mel = self.preprocessor.from_file(audio_path)  # [n_mels, T]
        mel = mel.unsqueeze(0).to(self.device)          # [1, n_mels, T]
        mel_lengths = torch.tensor([mel.shape[2]], device=self.device)

        # Encode
        encoder_out, encoder_lengths, encoder_padding_mask = self.model.encoder(
            mel, mel_lengths
        )

        # Build BOS sequence: [BOS, LANG_TAG]
        lang_id = self.tokenizer.lang_nl_id if language == "nl" else self.tokenizer.lang_en_id
        bos_sequence = [self.tokenizer.bos_id, lang_id]

        if beam_size <= 1:
            # Greedy decoding
            token_ids = self._greedy_decode(
                encoder_out, encoder_padding_mask, bos_sequence, max_length
            )
        else:
            # Beam search
            token_ids = beam_search_decode(
                self.model,
                encoder_out,
                encoder_padding_mask,
                bos_id=self.tokenizer.bos_id,
                eos_id=self.tokenizer.eos_id,
                beam_size=beam_size,
                max_length=max_length,
            )

        # Decode tokens to text
        text = self.tokenizer.decode(token_ids)
        return text.strip()

    def _greedy_decode(
        self,
        encoder_out: torch.Tensor,
        encoder_padding_mask: torch.Tensor,
        bos_sequence: list,
        max_length: int,
    ) -> list:
        """Greedy autoregressive decoding."""
        generated = list(bos_sequence)

        for _ in range(max_length - len(bos_sequence)):
            decoder_input = torch.tensor(
                [generated], dtype=torch.long, device=self.device
            )

            logits = self.model.decoder(
                decoder_input,
                encoder_out,
                encoder_padding_mask=encoder_padding_mask,
            )

            next_token = logits[0, -1].argmax().item()
            generated.append(next_token)

            if next_token == self.tokenizer.eos_id:
                break

        return generated

    @torch.no_grad()
    def transcribe_batch(
        self,
        audio_paths: list,
        language: str = "nl",
        beam_size: int = 1,
    ) -> list:
        """Transcribe multiple audio files.

        Uses greedy decoding by default for speed. Set beam_size > 1 for better quality.
        """
        return [
            self.transcribe(path, language=language, beam_size=beam_size)
            for path in audio_paths
        ]
