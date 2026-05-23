"""BPE Tokenizer using SentencePiece for Dutch/English STT."""

import os
from pathlib import Path
from typing import List, Optional

import sentencepiece as spm


# Special tokens
SPECIAL_TOKENS = {
    "<pad>": 0,
    "<s>": 1,      # BOS / start of transcript
    "</s>": 2,     # EOS / end of transcript
    "<unk>": 3,
    "<nl>": 4,     # Dutch language tag
    "<en>": 5,     # English language tag
    "<blank>": 6,  # CTC blank / silence
}


class STTTokenizer:
    """BPE tokenizer for speech-to-text with language tags."""

    def __init__(self, model_path: str):
        """Load a trained SentencePiece model.

        Args:
            model_path: Path to the .model file.
        """
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(model_path)
        self.model_path = model_path

        # Special token IDs
        self.pad_id = SPECIAL_TOKENS["<pad>"]
        self.bos_id = SPECIAL_TOKENS["<s>"]
        self.eos_id = SPECIAL_TOKENS["</s>"]
        self.unk_id = SPECIAL_TOKENS["<unk>"]
        self.lang_nl_id = SPECIAL_TOKENS["<nl>"]
        self.lang_en_id = SPECIAL_TOKENS["<en>"]
        self.blank_id = SPECIAL_TOKENS["<blank>"]

    @property
    def vocab_size(self) -> int:
        return self.sp.GetPieceSize()

    def encode(
        self,
        text: str,
        language: str = "nl",
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[int]:
        """Encode text to token IDs with language tag.

        Args:
            text: Input text string.
            language: Language code ("nl" for Dutch, "en" for English).
            add_bos: Whether to prepend BOS + language tag.
            add_eos: Whether to append EOS.

        Returns:
            List of token IDs.
        """
        ids = self.sp.Encode(text.strip().lower())

        if add_bos:
            lang_id = self.lang_nl_id if language == "nl" else self.lang_en_id
            ids = [self.bos_id, lang_id] + ids

        if add_eos:
            ids = ids + [self.eos_id]

        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode token IDs back to text, stripping special tokens."""
        special_ids = set(SPECIAL_TOKENS.values())
        filtered = [i for i in ids if i not in special_ids]
        return self.sp.Decode(filtered)

    def batch_encode(
        self,
        texts: List[str],
        language: str = "nl",
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[List[int]]:
        """Encode a batch of texts."""
        return [
            self.encode(t, language=language, add_bos=add_bos, add_eos=add_eos)
            for t in texts
        ]

    def batch_decode(self, batch_ids: List[List[int]]) -> List[str]:
        """Decode a batch of token ID sequences."""
        return [self.decode(ids) for ids in batch_ids]

    @staticmethod
    def train(
        input_texts: List[str],
        output_dir: str,
        vocab_size: int = 5000,
        model_prefix: str = "stt_bpe",
        character_coverage: float = 1.0,
    ) -> str:
        """Train a new SentencePiece BPE tokenizer.

        Args:
            input_texts: List of text strings to train on.
            output_dir: Directory to save the model.
            vocab_size: Target vocabulary size.
            model_prefix: Prefix for output files.
            character_coverage: Character coverage for BPE (1.0 for Dutch/English).

        Returns:
            Path to the trained .model file.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Write texts to a temp file for SentencePiece
        train_file = os.path.join(output_dir, "train_corpus.txt")
        with open(train_file, "w", encoding="utf-8") as f:
            for text in input_texts:
                f.write(text.strip().lower() + "\n")

        model_path = os.path.join(output_dir, model_prefix)

        # Build user-defined symbols string
        user_symbols = ",".join(
            k for k in SPECIAL_TOKENS.keys()
            if k not in {"<pad>", "<s>", "</s>", "<unk>"}
        )

        spm.SentencePieceTrainer.Train(
            input=train_file,
            model_prefix=model_path,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=character_coverage,
            pad_id=SPECIAL_TOKENS["<pad>"],
            bos_id=SPECIAL_TOKENS["<s>"],
            eos_id=SPECIAL_TOKENS["</s>"],
            unk_id=SPECIAL_TOKENS["<unk>"],
            user_defined_symbols=user_symbols,
            normalization_rule_name="nmt_nfkc_cf",
            num_threads=os.cpu_count(),
            train_extremely_large_corpus=False,
        )

        final_path = model_path + ".model"

        # Clean up temp file
        if os.path.exists(train_file):
            os.remove(train_file)

        return final_path
