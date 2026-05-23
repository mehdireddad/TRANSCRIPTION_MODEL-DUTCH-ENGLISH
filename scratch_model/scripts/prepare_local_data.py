"""Prepare local Dutch call recordings for STT training.

Parses AWS Transcribe JSON outputs, matches them to WAV files by duration,
segments long audio into 5-30s chunks based on speaker turns and pauses,
and generates a training manifest (CSV).

Usage:
    python scripts/prepare_local_data.py
"""

import json
import os
import sys

import torchaudio
import torch

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAV_DIR = os.path.join(PROJECT_ROOT, "rec_dutch_ago")
JSON_DIR = os.path.join(PROJECT_ROOT, "tarnscription.JSON")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "dutch_calls")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "data", "manifests", "dutch_calls.csv")

# Segmentation config
MIN_SEGMENT_SEC = 5.0
MAX_SEGMENT_SEC = 30.0
PAUSE_THRESHOLD_SEC = 1.5  # Split on pauses longer than this


def load_all_jsons(json_dir):
    """Load all Transcribe JSON files, return list of (job_name, data, path)."""
    results = []
    for root, dirs, files in os.walk(json_dir):
        for f in sorted(files):
            if f.endswith(".json"):
                fpath = os.path.join(root, f)
                with open(fpath, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                results.append((data["jobName"], data, fpath))
    return results


def get_wav_durations(wav_dir):
    """Get duration of each WAV file."""
    durations = {}
    for w in sorted(os.listdir(wav_dir)):
        if w.endswith(".wav"):
            info = torchaudio.info(os.path.join(wav_dir, w))
            durations[w] = info.num_frames / info.sample_rate
    return durations


def get_json_duration(data):
    """Get the last timestamp from a Transcribe JSON."""
    items = data["results"].get("items", [])
    max_time = 0.0
    for item in items:
        if "end_time" in item:
            max_time = max(max_time, float(item["end_time"]))
    return max_time


def match_json_to_wav(jsons, wav_durations, max_diff=5.0):
    """Match JSON files to WAV files by comparing audio duration."""
    matches = {}
    used_wavs = set()

    for job_name, data, jpath in jsons:
        jdur = get_json_duration(data)
        best_match = None
        best_diff = float("inf")

        for wav, wdur in wav_durations.items():
            if wav not in used_wavs:
                diff = abs(wdur - jdur)
                if diff < best_diff:
                    best_diff = diff
                    best_match = wav

        if best_match and best_diff < max_diff:
            matches[job_name] = {
                "wav": best_match,
                "data": data,
                "json_path": jpath,
                "diff": best_diff,
            }
            used_wavs.add(best_match)
        else:
            print(f"  SKIP: {job_name} (no WAV match, dur={jdur:.1f}s)")

    return matches


def extract_word_timestamps(data):
    """Extract word-level timestamps from Transcribe JSON.

    Returns list of dicts: {word, start, end, speaker, confidence}
    """
    words = []
    for item in data["results"].get("items", []):
        if item["type"] == "pronunciation":
            alt = item["alternatives"][0]
            words.append({
                "word": alt["content"],
                "start": float(item["start_time"]),
                "end": float(item["end_time"]),
                "speaker": item.get("speaker_label", "spk_0"),
                "confidence": float(alt["confidence"]),
            })
        elif item["type"] == "punctuation":
            # Attach punctuation to previous word
            if words:
                words[-1]["word"] += item["alternatives"][0]["content"]
    return words


def segment_words(words, min_sec=MIN_SEGMENT_SEC, max_sec=MAX_SEGMENT_SEC,
                  pause_threshold=PAUSE_THRESHOLD_SEC):
    """Split word list into segments of min_sec..max_sec duration.

    Split points (in priority order):
    1. Pauses > pause_threshold
    2. Speaker changes
    3. Hard cut at max_sec
    """
    if not words:
        return []

    segments = []
    current_words = [words[0]]
    seg_start = words[0]["start"]

    for i in range(1, len(words)):
        w = words[i]
        prev = words[i - 1]
        current_dur = w["end"] - seg_start
        gap = w["start"] - prev["end"]
        speaker_change = w["speaker"] != prev["speaker"]

        # Decide whether to split
        should_split = False

        if current_dur >= max_sec:
            # Hard cut
            should_split = True
        elif current_dur >= min_sec:
            if gap >= pause_threshold:
                should_split = True
            elif speaker_change and gap >= 0.3:
                should_split = True

        if should_split:
            seg_text = " ".join(cw["word"] for cw in current_words)
            seg_end = prev["end"]
            avg_conf = sum(cw["confidence"] for cw in current_words) / len(current_words)
            segments.append({
                "start": seg_start,
                "end": seg_end,
                "text": seg_text,
                "confidence": avg_conf,
                "n_words": len(current_words),
            })
            current_words = [w]
            seg_start = w["start"]
        else:
            current_words.append(w)

    # Last segment
    if current_words:
        seg_text = " ".join(cw["word"] for cw in current_words)
        seg_end = current_words[-1]["end"]
        dur = seg_end - seg_start
        avg_conf = sum(cw["confidence"] for cw in current_words) / len(current_words)
        # Only keep if long enough (or if it's the only segment)
        if dur >= min_sec or not segments:
            segments.append({
                "start": seg_start,
                "end": seg_end,
                "text": seg_text,
                "confidence": avg_conf,
                "n_words": len(current_words),
            })

    return segments


def cut_audio_segment(wav_path, start_sec, end_sec, output_path, sample_rate=16000):
    """Cut a segment from a WAV file and save it."""
    waveform, sr = torchaudio.load(wav_path)

    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(sr, sample_rate)(waveform)
        sr = sample_rate

    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    start_frame = int(start_sec * sr)
    end_frame = int(end_sec * sr)

    # Add small padding (0.1s) on each side
    padding = int(0.1 * sr)
    start_frame = max(0, start_frame - padding)
    end_frame = min(waveform.shape[1], end_frame + padding)

    segment = waveform[:, start_frame:end_frame]
    torchaudio.save(output_path, segment, sr)
    return segment.shape[1] / sr


def main():
    print("=" * 60)
    print("Preparing local Dutch call recordings for training")
    print("=" * 60)

    # Create output dirs
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)

    # Load data
    print("\n[1/5] Loading transcription JSONs...")
    jsons = load_all_jsons(JSON_DIR)
    print(f"  Found {len(jsons)} JSON files")

    print("\n[2/5] Reading WAV file durations...")
    wav_durations = get_wav_durations(WAV_DIR)
    print(f"  Found {len(wav_durations)} WAV files")

    print("\n[3/5] Matching JSONs to WAVs by duration...")
    matches = match_json_to_wav(jsons, wav_durations)
    print(f"  Matched {len(matches)} files")

    # Filter out very short transcriptions (voicemail, etc.)
    MIN_WORDS = 10
    usable = {k: v for k, v in matches.items()
              if len(v["data"]["results"].get("items", [])) >= MIN_WORDS}
    print(f"  Usable (>={MIN_WORDS} words): {len(usable)} files")

    print("\n[4/5] Segmenting audio and extracting clips...")
    manifest_rows = []
    total_segments = 0
    total_duration = 0.0

    for job_name, info in sorted(usable.items()):
        wav_path = os.path.join(WAV_DIR, info["wav"])
        words = extract_word_timestamps(info["data"])
        segments = segment_words(words)

        for seg_idx, seg in enumerate(segments):
            seg_filename = f"{job_name}_seg{seg_idx:03d}.wav"
            seg_path = os.path.join(OUTPUT_DIR, seg_filename)

            duration = cut_audio_segment(wav_path, seg["start"], seg["end"], seg_path)

            manifest_rows.append({
                "audio_path": os.path.join("data", "processed", "dutch_calls", seg_filename),
                "transcription": seg["text"],
                "duration": round(duration, 2),
                "confidence": round(seg["confidence"], 3),
                "source_file": info["wav"],
                "language": "nl",
            })
            total_segments += 1
            total_duration += duration

        print(f"  {job_name}: {len(segments)} segments from {info['wav']}")

    print(f"\n[5/5] Writing manifest to {MANIFEST_PATH}...")
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        # CSV header
        f.write("audio_path|transcription|duration|confidence|source_file|language\n")
        for row in manifest_rows:
            f.write(
                f"{row['audio_path']}|{row['transcription']}|{row['duration']}|"
                f"{row['confidence']}|{row['source_file']}|{row['language']}\n"
            )

    print(f"\n{'=' * 60}")
    print(f"DONE!")
    print(f"  Total segments:  {total_segments}")
    print(f"  Total duration:  {total_duration / 60:.1f} min")
    print(f"  Manifest:        {MANIFEST_PATH}")
    print(f"  Audio segments:  {OUTPUT_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
