"""REST API server for the STT model using FastAPI.

Usage:
    python scripts/api_server.py --checkpoint checkpoints/best_model.pt
    python scripts/api_server.py --checkpoint checkpoints/best_model.pt --port 8080 --optimize

Endpoints:
    POST /transcribe          - Transcribe an uploaded audio file
    POST /transcribe/stream   - Transcribe long audio with streaming
    POST /transcribe/timestamps - Transcribe with word-level timestamps
    GET  /health              - Health check
    GET  /info                - Model info
"""

import argparse
import io
import logging
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)


def create_app(checkpoint_path: str, tokenizer_path: str, model_size: str, optimize: bool = False):
    """Create and configure the FastAPI app."""
    from fastapi import FastAPI, File, UploadFile, Query
    from fastapi.responses import JSONResponse

    import torch
    from src.config.model_config import MODEL_CONFIGS
    from src.data.tokenizer import STTTokenizer
    from src.data.preprocessing import AudioPreprocessor
    from src.model.stt_model import SpeechToTextModel
    from src.inference.transcriber import Transcriber
    from src.inference.streaming import StreamingTranscriber
    from src.inference.timestamps import TimestampGenerator

    app = FastAPI(
        title="STT API",
        description="Speech-to-Text Transcription API (Dutch/English)",
        version="0.1.0",
    )

    # Load model once at startup
    model_config = MODEL_CONFIGS[model_size]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = STTTokenizer(tokenizer_path)
    model_config.vocab_size = tokenizer.vocab_size
    model_config.pad_token_id = tokenizer.pad_id
    model_config.bos_token_id = tokenizer.bos_id
    model_config.eos_token_id = tokenizer.eos_id

    preprocessor = AudioPreprocessor(
        sample_rate=model_config.sample_rate,
        n_mels=model_config.n_mels,
        n_fft=model_config.n_fft,
        hop_length=model_config.hop_length,
        win_length=model_config.win_length,
    )

    transcriber = Transcriber.from_checkpoint(
        checkpoint_path, tokenizer_path, model_config, device=str(device)
    )

    if optimize:
        from src.inference.optimize import optimize_for_inference
        transcriber.model = optimize_for_inference(
            transcriber.model, device=str(device)
        )

    streaming_transcriber = StreamingTranscriber(
        transcriber.model, tokenizer, preprocessor, device=str(device)
    )
    timestamp_gen = TimestampGenerator(
        transcriber.model, tokenizer, preprocessor, device=str(device)
    )

    logger.info(f"Model loaded on {device} (size={model_size}, optimize={optimize})")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/info")
    async def info():
        return {
            "model_size": model_size,
            "device": str(device),
            "vocab_size": tokenizer.vocab_size,
            "languages": ["nl", "en"],
            "parameters": transcriber.model.count_parameters(),
        }

    @app.post("/transcribe")
    async def transcribe(
        file: UploadFile = File(...),
        language: str = Query("nl", regex="^(nl|en)$"),
        beam_size: int = Query(5, ge=1, le=20),
    ):
        start = time.time()

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            text = transcriber.transcribe(
                tmp_path, language=language, beam_size=beam_size
            )
            elapsed = time.time() - start

            return {
                "text": text,
                "language": language,
                "processing_time": round(elapsed, 3),
            }
        finally:
            os.unlink(tmp_path)

    @app.post("/transcribe/stream")
    async def transcribe_stream(
        file: UploadFile = File(...),
        language: str = Query("nl", regex="^(nl|en)$"),
        beam_size: int = Query(1, ge=1, le=20),
    ):
        start = time.time()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            segments = streaming_transcriber.transcribe_with_segments(
                tmp_path, language=language, beam_size=beam_size
            )
            full_text = " ".join(s["text"] for s in segments)
            elapsed = time.time() - start

            return {
                "text": full_text,
                "segments": segments,
                "language": language,
                "processing_time": round(elapsed, 3),
            }
        finally:
            os.unlink(tmp_path)

    @app.post("/transcribe/timestamps")
    async def transcribe_timestamps(
        file: UploadFile = File(...),
        language: str = Query("nl", regex="^(nl|en)$"),
        level: str = Query("word", regex="^(word|segment)$"),
    ):
        start = time.time()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            if level == "word":
                timestamps = timestamp_gen.generate_timestamps(
                    tmp_path, language=language
                )
            else:
                timestamps = timestamp_gen.generate_segment_timestamps(
                    tmp_path, language=language
                )

            full_text = " ".join(
                t.get("word", t.get("text", "")) for t in timestamps
            )
            elapsed = time.time() - start

            return {
                "text": full_text,
                "timestamps": timestamps,
                "level": level,
                "language": language,
                "processing_time": round(elapsed, 3),
            }
        finally:
            os.unlink(tmp_path)

    return app


def main():
    parser = argparse.ArgumentParser(description="STT API Server")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer/stt_bpe.model")
    parser.add_argument("--model_size", type=str, default="tiny")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--optimize", action="store_true")
    args = parser.parse_args()

    app = create_app(args.checkpoint, args.tokenizer, args.model_size, args.optimize)

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
