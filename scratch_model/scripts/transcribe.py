"""Full-featured CLI for transcribing audio with the STT model.

Usage:
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio recording.wav
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio_dir ./audio/ --language nl
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio recording.wav --beam_size 10
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio long_audio.wav --streaming
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio recording.wav --timestamps
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio recording.wav --format srt
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio recording.wav --optimize
"""

import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.model_config import MODEL_CONFIGS
from src.data.tokenizer import STTTokenizer
from src.inference.transcriber import Transcriber
from src.utils.audio_utils import find_audio_files, get_audio_duration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)
logger = logging.getLogger(__name__)


def format_time_srt(seconds: float) -> str:
    """Format seconds to SRT timestamp: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_time_vtt(seconds: float) -> str:
    """Format seconds to WebVTT timestamp: HH:MM:SS.mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def output_plain(results: list, output_file=None):
    """Output plain text transcription."""
    lines = []
    for path, text in results:
        if len(results) > 1:
            lines.append(f"[{os.path.basename(path)}]")
        lines.append(text)
        lines.append("")

    output = "\n".join(lines).strip()
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(output + "\n")
    else:
        print(output)


def output_json(results: list, output_file=None):
    """Output JSON format."""
    data = []
    for path, text in results:
        entry = {"file": os.path.basename(path), "text": text}
        if isinstance(text, list):
            entry = {"file": os.path.basename(path), "segments": text}
        data.append(entry)

    output = json.dumps(data, ensure_ascii=False, indent=2)
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(output + "\n")
    else:
        print(output)


def output_srt(segments_results: list, output_file=None):
    """Output SRT subtitle format."""
    lines = []
    idx = 1
    for path, segments in segments_results:
        if not isinstance(segments, list):
            lines.append(f"{idx}")
            lines.append(f"00:00:00,000 --> 00:00:30,000")
            lines.append(str(segments))
            lines.append("")
            idx += 1
            continue
        for seg in segments:
            lines.append(f"{idx}")
            lines.append(
                f"{format_time_srt(seg['start'])} --> {format_time_srt(seg['end'])}"
            )
            lines.append(seg["text"])
            lines.append("")
            idx += 1

    output = "\n".join(lines)
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(output)
    else:
        print(output)


def output_vtt(segments_results: list, output_file=None):
    """Output WebVTT subtitle format."""
    lines = ["WEBVTT", ""]
    for path, segments in segments_results:
        if not isinstance(segments, list):
            lines.append(f"00:00:00.000 --> 00:00:30.000")
            lines.append(str(segments))
            lines.append("")
            continue
        for seg in segments:
            lines.append(
                f"{format_time_vtt(seg['start'])} --> {format_time_vtt(seg['end'])}"
            )
            lines.append(seg["text"])
            lines.append("")

    output = "\n".join(lines)
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(output)
    else:
        print(output)


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio with STT model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Basic transcription:
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio file.wav

  Dutch with beam search:
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio file.wav --language nl --beam_size 10

  Long audio with streaming:
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio long.wav --streaming

  Generate timestamps (SRT format):
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio file.wav --timestamps --format srt

  Batch transcription:
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio_dir ./recordings/ --output results.json --format json

  Optimized inference:
    python scripts/transcribe.py --checkpoint checkpoints/best_model.pt --audio file.wav --optimize
        """,
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer/stt_bpe.model")
    parser.add_argument("--model_size", type=str, default="tiny",
                        choices=["tiny", "small", "medium", "large"])
    parser.add_argument("--audio", type=str, default=None,
                        help="Path to a single audio file")
    parser.add_argument("--audio_dir", type=str, default=None,
                        help="Directory of audio files")
    parser.add_argument("--language", type=str, default="nl",
                        choices=["nl", "en"])
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--output", type=str, default=None,
                        help="Output file path (default: stdout)")
    parser.add_argument("--format", type=str, default="text",
                        choices=["text", "json", "srt", "vtt"],
                        help="Output format")
    parser.add_argument("--streaming", action="store_true",
                        help="Use streaming mode for long audio")
    parser.add_argument("--timestamps", action="store_true",
                        help="Generate word/segment timestamps")
    parser.add_argument("--optimize", action="store_true",
                        help="Apply inference optimizations (compile + quantize)")
    parser.add_argument("--chunk_seconds", type=float, default=25.0,
                        help="Chunk size for streaming mode (seconds)")
    args = parser.parse_args()

    if args.audio is None and args.audio_dir is None:
        parser.error("Provide either --audio or --audio_dir")

    # Collect audio files
    audio_files = []
    if args.audio:
        audio_files.append(args.audio)
    if args.audio_dir:
        audio_files.extend(find_audio_files(args.audio_dir))

    if not audio_files:
        logger.error("No audio files found!")
        return

    logger.info(f"Found {len(audio_files)} audio file(s)")
    logger.info(f"Language: {args.language.upper()} | Beam: {args.beam_size}")

    model_config = MODEL_CONFIGS[args.model_size]

    if args.timestamps:
        # Use timestamp generator
        from src.inference.timestamps import TimestampGenerator
        from src.data.preprocessing import AudioPreprocessor
        from src.data.tokenizer import STTTokenizer
        from src.model.stt_model import SpeechToTextModel

        tokenizer = STTTokenizer(args.tokenizer)
        model_config.vocab_size = tokenizer.vocab_size

        preprocessor = AudioPreprocessor(
            sample_rate=model_config.sample_rate,
            n_mels=model_config.n_mels,
            n_fft=model_config.n_fft,
            hop_length=model_config.hop_length,
            win_length=model_config.win_length,
        )

        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = SpeechToTextModel.from_config(model_config, use_ctc=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

        ts_gen = TimestampGenerator(model, tokenizer, preprocessor, device=str(device))

        results = []
        for audio_path in audio_files:
            start = time.time()
            segments = ts_gen.generate_segment_timestamps(
                audio_path, language=args.language
            )
            elapsed = time.time() - start
            logger.info(f"[{os.path.basename(audio_path)}] {len(segments)} segments ({elapsed:.2f}s)")
            results.append((audio_path, segments))

        if args.format == "srt":
            output_srt(results, args.output)
        elif args.format == "vtt":
            output_vtt(results, args.output)
        elif args.format == "json":
            output_json(results, args.output)
        else:
            for path, segments in results:
                for seg in segments:
                    print(f"[{seg['start']:.2f}s - {seg['end']:.2f}s] {seg['text']}")
        return

    if args.streaming:
        # Use streaming transcriber for long audio
        from src.inference.streaming import StreamingTranscriber
        from src.data.preprocessing import AudioPreprocessor
        from src.data.tokenizer import STTTokenizer
        from src.model.stt_model import SpeechToTextModel

        tokenizer = STTTokenizer(args.tokenizer)
        model_config.vocab_size = tokenizer.vocab_size

        preprocessor = AudioPreprocessor(
            sample_rate=model_config.sample_rate,
            n_mels=model_config.n_mels,
            n_fft=model_config.n_fft,
            hop_length=model_config.hop_length,
            win_length=model_config.win_length,
        )

        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = SpeechToTextModel.from_config(model_config, use_ctc=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

        if args.optimize:
            from src.inference.optimize import optimize_for_inference
            model = optimize_for_inference(model, device=str(device))

        streamer = StreamingTranscriber(
            model, tokenizer, preprocessor,
            device=str(device),
            chunk_seconds=args.chunk_seconds,
        )

        results = []
        for audio_path in audio_files:
            start = time.time()
            if args.format in ("srt", "vtt"):
                segments = streamer.transcribe_with_segments(
                    audio_path, language=args.language, beam_size=args.beam_size
                )
                results.append((audio_path, segments))
            else:
                text = streamer.transcribe(
                    audio_path, language=args.language, beam_size=args.beam_size
                )
                results.append((audio_path, text))
            elapsed = time.time() - start
            logger.info(f"[{os.path.basename(audio_path)}] ({elapsed:.2f}s)")

        if args.format == "srt":
            output_srt(results, args.output)
        elif args.format == "vtt":
            output_vtt(results, args.output)
        elif args.format == "json":
            output_json(results, args.output)
        else:
            output_plain(results, args.output)
        return

    # Standard transcription
    transcriber = Transcriber.from_checkpoint(
        args.checkpoint, args.tokenizer, model_config
    )

    if args.optimize:
        from src.inference.optimize import optimize_for_inference
        transcriber.model = optimize_for_inference(
            transcriber.model, device=str(transcriber.device)
        )

    logger.info(f"Model loaded on {transcriber.device}")

    results = []
    total_audio_duration = 0.0
    total_processing_time = 0.0

    for audio_path in audio_files:
        start = time.time()
        text = transcriber.transcribe(
            audio_path,
            language=args.language,
            beam_size=args.beam_size,
        )
        elapsed = time.time() - start
        total_processing_time += elapsed

        try:
            duration = get_audio_duration(audio_path)
            total_audio_duration += duration
            rtf = elapsed / duration
            logger.info(
                f"[{os.path.basename(audio_path)}] "
                f"({duration:.1f}s audio, {elapsed:.2f}s proc, RTF={rtf:.2f})"
            )
        except Exception:
            logger.info(f"[{os.path.basename(audio_path)}] ({elapsed:.2f}s)")

        logger.info(f"  >> {text}")
        results.append((audio_path, text))

    # Summary
    if len(audio_files) > 1:
        logger.info(f"\nTotal: {len(audio_files)} files, "
                     f"{total_audio_duration:.1f}s audio, "
                     f"{total_processing_time:.2f}s processing")
        if total_audio_duration > 0:
            logger.info(f"Overall RTF: {total_processing_time / total_audio_duration:.2f}")

    # Output
    if args.format == "json":
        output_json(results, args.output)
    else:
        output_plain(results, args.output)


if __name__ == "__main__":
    main()
