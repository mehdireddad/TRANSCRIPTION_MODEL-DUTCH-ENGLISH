"""Web interface for Whisper Dutch STT - drag & drop audio or use microphone.

Usage:
    python model_wsp_dutch/web_app.py
    python model_wsp_dutch/web_app.py --model model_wsp_dutch/final_model --port 8080
"""

import argparse
import os
import sys
import tempfile
import logging

from flask import Flask, render_template_string, request, jsonify
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
model = None
processor = None
device = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dutch STT — Whisper</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }

        body {
            font-family: 'Segoe UI', -apple-system, sans-serif;
            background: #0f1b2d;
            color: #d1d5db;
            min-height: 100vh;
        }

        .topbar {
            background: #1a2332;
            border-bottom: 1px solid #2d3a4a;
            padding: 14px 32px;
            display: flex;
            align-items: center;
            gap: 16px;
        }
        .topbar .logo {
            font-size: 18px;
            font-weight: 700;
            color: #ff9900;
        }
        .topbar .separator { color: #4a5568; font-size: 20px; }
        .topbar .title { font-size: 16px; color: #e2e8f0; font-weight: 500; }
        .topbar .badge {
            background: #1a365d;
            color: #63b3ed;
            font-size: 11px;
            padding: 3px 10px;
            border-radius: 4px;
            font-weight: 600;
            letter-spacing: 0.5px;
        }

        .container {
            max-width: 960px;
            margin: 0 auto;
            padding: 32px 24px;
        }

        h1 { font-size: 24px; font-weight: 600; color: #f7fafc; margin-bottom: 4px; }
        .subtitle { color: #718096; font-size: 14px; margin-bottom: 28px; }

        .card {
            background: #1a2332;
            border: 1px solid #2d3a4a;
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 20px;
        }
        .card-title {
            font-size: 15px;
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 16px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .card-title .icon { font-size: 18px; }

        .drop-zone {
            border: 2px dashed #3d4f65;
            border-radius: 10px;
            padding: 48px;
            text-align: center;
            transition: all 0.2s;
            cursor: pointer;
            background: #0f1b2d;
        }
        .drop-zone:hover, .drop-zone.dragover {
            border-color: #ff9900;
            background: rgba(255, 153, 0, 0.04);
        }
        .drop-zone .icon-large { font-size: 40px; margin-bottom: 12px; }
        .drop-zone p { color: #718096; font-size: 14px; }
        .drop-zone .browse-link { color: #63b3ed; cursor: pointer; text-decoration: underline; }
        .file-input { display: none; }

        .controls {
            display: flex;
            gap: 12px;
            align-items: center;
            margin-top: 16px;
            flex-wrap: wrap;
        }

        .lang-select {
            background: #0f1b2d;
            border: 1px solid #3d4f65;
            color: #e2e8f0;
            padding: 10px 14px;
            border-radius: 8px;
            font-size: 14px;
            cursor: pointer;
        }

        .mic-btn {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 10px 20px;
            border-radius: 8px;
            border: 1px solid #3d4f65;
            background: #0f1b2d;
            color: #e2e8f0;
            font-size: 14px;
            cursor: pointer;
            transition: all 0.2s;
        }
        .mic-btn:hover { border-color: #63b3ed; color: #63b3ed; }
        .mic-btn.recording {
            background: #742a2a;
            border-color: #fc8181;
            color: #feb2b2;
            animation: pulse 1.5s infinite;
        }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }

        .transcribe-btn {
            padding: 10px 24px;
            border-radius: 8px;
            border: none;
            background: #ff9900;
            color: #1a1a1a;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s;
            margin-left: auto;
        }
        .transcribe-btn:hover { background: #ffad33; }
        .transcribe-btn:disabled { background: #4a5568; color: #718096; cursor: not-allowed; }

        .file-info {
            display: none;
            background: #243447;
            border-radius: 8px;
            padding: 12px 16px;
            margin-top: 12px;
            font-size: 13px;
            color: #a0aec0;
            align-items: center;
            gap: 10px;
        }
        .file-info.visible { display: flex; }
        .file-info .name { color: #e2e8f0; font-weight: 500; }
        .file-info .remove { margin-left: auto; color: #fc8181; cursor: pointer; font-size: 18px; }

        .result-area { min-height: 160px; position: relative; }
        .result-text {
            font-size: 16px;
            line-height: 1.8;
            color: #e2e8f0;
            white-space: pre-wrap;
            word-wrap: break-word;
        }
        .placeholder-text { color: #4a5568; font-style: italic; font-size: 14px; }

        .stats {
            display: flex;
            gap: 24px;
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid #2d3a4a;
            font-size: 13px;
            color: #718096;
        }
        .stats .stat-value { color: #a0aec0; font-weight: 600; }

        .spinner { display: none; text-align: center; padding: 32px; }
        .spinner.active { display: block; }
        .spinner .dots span {
            display: inline-block; width: 10px; height: 10px;
            border-radius: 50%; background: #ff9900; margin: 0 4px;
            animation: bounce 1.4s infinite ease-in-out;
        }
        .spinner .dots span:nth-child(1) { animation-delay: -0.32s; }
        .spinner .dots span:nth-child(2) { animation-delay: -0.16s; }
        @keyframes bounce { 0%, 80%, 100% { transform: scale(0); } 40% { transform: scale(1); } }
        .spinner p { margin-top: 12px; color: #718096; font-size: 13px; }

        .audio-player { display: none; margin-top: 12px; }
        .audio-player.visible { display: block; }
        .audio-player audio { width: 100%; height: 40px; border-radius: 8px; }

        .footer { text-align: center; padding: 24px; color: #4a5568; font-size: 12px; }
    </style>
</head>
<body>
    <div class="topbar">
        <span class="logo">Whisper STT</span>
        <span class="separator">|</span>
        <span class="title">Transcription</span>
        <span class="badge">DUTCH — FINE-TUNED</span>
    </div>

    <div class="container">
        <h1>Speech to Text</h1>
        <p class="subtitle">Transcribe your audio files or speak directly into the microphone</p>

        <div class="card">
            <div class="card-title">
                <span class="icon">&#127925;</span> Audio source
            </div>

            <div class="drop-zone" id="dropZone">
                <div class="icon-large">&#128193;</div>
                <p>Drag and drop an audio file here</p>
                <p style="margin-top: 6px;">or <span class="browse-link" onclick="document.getElementById('fileInput').click()">browse your files</span></p>
                <p style="margin-top: 10px; font-size: 12px; color: #4a5568;">WAV, MP3, FLAC, OGG — Max 30s</p>
            </div>
            <input type="file" id="fileInput" class="file-input" accept="audio/*">

            <div class="file-info" id="fileInfo">
                <span>&#128206;</span>
                <span class="name" id="fileName"></span>
                <span id="fileDuration"></span>
                <span class="remove" id="removeFile" title="Remove">&#10005;</span>
            </div>

            <div class="audio-player" id="audioPlayer">
                <audio controls id="audioElement"></audio>
            </div>

            <div class="controls">
                <select class="lang-select" id="langSelect">
                    <option value="nl">&#127475;&#127473; Dutch</option>
                    <option value="en">&#127468;&#127463; English</option>
                </select>
                <button class="mic-btn" id="micBtn" onclick="toggleMic()">
                    <span id="micIcon">&#127908;</span>
                    <span id="micLabel">Record</span>
                </button>
                <button class="transcribe-btn" id="transcribeBtn" onclick="transcribe()" disabled>
                    Transcribe
                </button>
            </div>
        </div>

        <div class="card">
            <div class="card-title">
                <span class="icon">&#128221;</span> Result
            </div>

            <div class="result-area">
                <div class="spinner" id="spinner">
                    <div class="dots">
                        <span></span><span></span><span></span>
                    </div>
                    <p>Transcribing...</p>
                </div>
                <div id="resultContent">
                    <p class="placeholder-text">Transcription result will appear here...</p>
                </div>
            </div>

            <div class="stats" id="stats" style="display: none;">
                <div>Audio duration: <span class="stat-value" id="statDuration">-</span></div>
                <div>Processing time: <span class="stat-value" id="statProcessing">-</span></div>
                <div>Language: <span class="stat-value" id="statLang">-</span></div>
                <div>Model: <span class="stat-value">Whisper Small (fine-tuned)</span></div>
            </div>
        </div>
    </div>

    <div class="footer">
        Whisper Small — Fine-tuned on Dutch call recordings — PyTorch
    </div>

    <script>
        let audioFile = null;
        let mediaRecorder = null;
        let recordedChunks = [];
        let isRecording = false;

        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');

        dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
        dropZone.addEventListener('dragleave', () => { dropZone.classList.remove('dragover'); });
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault(); dropZone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
        });
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) handleFile(e.target.files[0]);
        });

        document.getElementById('removeFile').addEventListener('click', () => {
            audioFile = null;
            document.getElementById('fileInfo').classList.remove('visible');
            document.getElementById('audioPlayer').classList.remove('visible');
            document.getElementById('transcribeBtn').disabled = true;
            dropZone.style.display = 'block';
        });

        function handleFile(file) {
            audioFile = file;
            document.getElementById('fileName').textContent = file.name;
            document.getElementById('fileDuration').textContent = formatSize(file.size);
            document.getElementById('fileInfo').classList.add('visible');
            document.getElementById('transcribeBtn').disabled = false;
            dropZone.style.display = 'none';
            const url = URL.createObjectURL(file);
            document.getElementById('audioElement').src = url;
            document.getElementById('audioPlayer').classList.add('visible');
        }

        function formatSize(bytes) {
            if (bytes < 1024) return bytes + ' B';
            if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
            return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
        }

        async function toggleMic() {
            if (isRecording) stopRecording(); else startRecording();
        }

        async function startRecording() {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
                recordedChunks = [];
                mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
                mediaRecorder.onstop = () => {
                    const blob = new Blob(recordedChunks, { type: 'audio/webm' });
                    audioFile = new File([blob], 'microphone_recording.webm', { type: 'audio/webm' });
                    handleFile(audioFile);
                    stream.getTracks().forEach(t => t.stop());
                };
                mediaRecorder.start();
                isRecording = true;
                document.getElementById('micBtn').classList.add('recording');
                document.getElementById('micLabel').textContent = 'Stop';
                document.getElementById('micIcon').textContent = '\\u23F9\\uFE0F';
            } catch (err) {
                alert('Cannot access microphone. Please check permissions.');
            }
        }

        function stopRecording() {
            if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
            isRecording = false;
            document.getElementById('micBtn').classList.remove('recording');
            document.getElementById('micLabel').textContent = 'Record';
            document.getElementById('micIcon').textContent = '\\u1F3A4';
        }

        async function transcribe() {
            if (!audioFile) return;
            const lang = document.getElementById('langSelect').value;
            const btn = document.getElementById('transcribeBtn');
            const spinner = document.getElementById('spinner');
            const resultContent = document.getElementById('resultContent');
            const stats = document.getElementById('stats');

            btn.disabled = true; btn.textContent = 'Transcribing...';
            spinner.classList.add('active');
            resultContent.innerHTML = ''; stats.style.display = 'none';

            const startTime = performance.now();
            const formData = new FormData();
            formData.append('audio', audioFile);
            formData.append('language', lang);

            try {
                const response = await fetch('/transcribe', { method: 'POST', body: formData });
                const data = await response.json();
                const elapsed = ((performance.now() - startTime) / 1000).toFixed(1);
                spinner.classList.remove('active');

                if (data.error) {
                    resultContent.innerHTML = '<p style="color: #fc8181;">' + data.error + '</p>';
                } else {
                    resultContent.innerHTML = '<p class="result-text">' + data.text + '</p>';
                    document.getElementById('statDuration').textContent = data.duration + 's';
                    document.getElementById('statProcessing').textContent = elapsed + 's';
                    document.getElementById('statLang').textContent = lang === 'nl' ? 'Dutch' : 'English';
                    stats.style.display = 'flex';
                }
            } catch (err) {
                spinner.classList.remove('active');
                resultContent.innerHTML = '<p style="color: #fc8181;">Connection error.</p>';
            }
            btn.disabled = false; btn.textContent = 'Transcribe';
        }
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/transcribe", methods=["POST"])
def transcribe_audio():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    audio_file = request.files["audio"]
    language = request.form.get("language", "nl")

    suffix = os.path.splitext(audio_file.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Load and convert to 16kHz mono WAV
        waveform, sr = torchaudio.load(tmp_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
            sr = 16000

        duration = round(waveform.shape[1] / sr, 1)

        # Preprocess for Whisper
        input_features = processor.feature_extractor(
            waveform.squeeze().numpy(),
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features.to(device)

        # Generate
        forced_decoder_ids = processor.get_decoder_prompt_ids(
            language=("dutch" if language == "nl" else "english"),
            task="transcribe",
        )
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=225,
            )

        text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

        return jsonify({
            "text": text,
            "duration": duration,
            "language": language,
        })

    except Exception as e:
        logger.error(f"Transcription error: {e}")
        return jsonify({"error": f"Error: {str(e)}"}), 500

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def main():
    global model, processor, device

    parser = argparse.ArgumentParser(description="Whisper STT Web Interface")
    parser.add_argument("--model", default="model_wsp_dutch/final_model")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading Whisper model from {args.model}...")
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device).eval()
    processor = WhisperProcessor.from_pretrained(args.model)
    logger.info(f"Model loaded on {device}! Starting web server on port {args.port}...")

    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
