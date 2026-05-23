"""Setup script for the STT model package."""

from setuptools import setup, find_packages

setup(
    name="stt-model",
    version="0.2.0",
    description="Speech-to-Text Transcription Model (Dutch/English)",
    author="Mehdi",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.2.0",
        "torchaudio>=2.2.0",
        "sentencepiece>=0.1.99",
        "datasets>=2.16.0",
        "numpy>=1.24.0",
        "tensorboard>=2.15.0",
        "tqdm>=4.66.0",
        "rapidfuzz>=3.0.0",
        "soundfile>=0.12.0",
    ],
    extras_require={
        "api": [
            "fastapi>=0.109.0",
            "uvicorn>=0.27.0",
            "python-multipart>=0.0.6",
        ],
        "train": [
            "accelerate>=0.25.0",
            "librosa>=0.10.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "rich>=13.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "stt-train=scripts.train:main",
            "stt-eval=scripts.evaluate:main",
            "stt-transcribe=scripts.transcribe:main",
            "stt-api=scripts.api_server:main",
        ],
    },
)
