"""Prepare local Dutch call recordings for STT training.

Parses AWS Transcribe JSON outputs, matches them to WAV files by duration,
segments long audio into 5-30s chunks based on speaker turns and pauses,
and generates a training manifest (CSV).

Usage:
    python scripts/prepare_local_data.py
"""

# ============================================================
# STEP 0: Imports and configuration
# - torchaudio: for reading/writing WAV files and resampling
# - json: for parsing AWS Transcribe output files
# ============================================================
import json
import os
import sys

import torchaudio
import torch

# ============================================================
# Project paths
# - WAV_DIR: raw telephone call recordings (long WAV files)
# - JSON_DIR: AWS Transcribe JSON outputs (word-level timestamps)
# - OUTPUT_DIR: where the short audio segments will be saved
# - MANIFEST_PATH: the CSV file mapping each segment to its text
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAV_DIR = os.path.join(PROJECT_ROOT, "rec_dutch_ago")
JSON_DIR = os.path.join(PROJECT_ROOT, "tarnscription.JSON")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "dutch_calls")
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "data", "manifests", "dutch_calls.csv")

# ============================================================
# Segmentation settings
# - MIN_SEGMENT_SEC: minimum duration of a segment (too short = not useful)
# - MAX_SEGMENT_SEC: maximum duration (too long = hard for model to learn)
# - PAUSE_THRESHOLD_SEC: if silence > 1.5s, split here (natural break)
# ============================================================
MIN_SEGMENT_SEC = 5.0
MAX_SEGMENT_SEC = 30.0
PAUSE_THRESHOLD_SEC = 1.5


# ============================================================
# STEP 1: Load AWS Transcribe JSON files
# Each JSON contains word-level timestamps, speaker labels, and
# confidence scores produced by AWS Transcribe. We collect all
# of them from the JSON directory (including subdirectories).
# ============================================================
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


# ============================================================
# STEP 2: Measure WAV file durations
# We need the duration of each WAV to match it with its
# corresponding JSON file (since filenames don't always match).
# ============================================================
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


# ============================================================
# STEP 3: Match each JSON to its WAV file
# Since filenames don't correspond directly, we match by
# comparing durations: the JSON's last timestamp should be
# close to the WAV's total duration. We allow up to 5 seconds
# of difference (max_diff). Each WAV can only be matched once.
# ============================================================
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


# ============================================================
# STEP 4: Extract word-level timestamps from AWS Transcribe JSON
# AWS Transcribe gives us two types of items:
# - "pronunciation": an actual spoken word with start/end times
# - "punctuation": a comma, period, etc. (no timestamps)
# We attach punctuation to the previous word so the text reads
# naturally (e.g. "Hallo." instead of "Hallo" + ".").
# ============================================================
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
            if words:
                words[-1]["word"] += item["alternatives"][0]["content"]
    return words


# ============================================================
# STEP 5: Segment words into training-friendly chunks
# A full phone call can be several minutes long, but the model
# learns best from short segments (5-30 seconds). This function
# groups consecutive words into segments, splitting at:
#   1. Long pauses (>1.5s) — natural sentence boundaries
#   2. Speaker changes (with a small gap) — conversation turns
#   3. Hard cut at 30s — to enforce the maximum length
# Each segment becomes one training example: one audio clip
# paired with one transcription.
# ============================================================
def segment_words(words, min_sec=MIN_SEGMENT_SEC, max_sec=MAX_SEGMENT_SEC,
                  pause_threshold=PAUSE_THRESHOLD_SEC):
    """Split word list into segments of min_sec..max_sec duration."""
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

        should_split = False

        if current_dur >= max_sec:
            # Priority 3: hard cut — segment is too long
            should_split = True
        elif current_dur >= min_sec:
            if gap >= pause_threshold:
                # Priority 1: long pause — natural break point
                should_split = True
            elif speaker_change and gap >= 0.3:
                # Priority 2: speaker change with a short pause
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

    # Flush the last segment (keep it only if long enough or if it's the only one)
    if current_words:
        seg_text = " ".join(cw["word"] for cw in current_words)
        seg_end = current_words[-1]["end"]
        dur = seg_end - seg_start
        avg_conf = sum(cw["confidence"] for cw in current_words) / len(current_words)
        if dur >= min_sec or not segments:
            segments.append({
                "start": seg_start,
                "end": seg_end,
                "text": seg_text,
                "confidence": avg_conf,
                "n_words": len(current_words),
            })

    return segments


# ============================================================
# STEP 6: Cut audio segments from the full WAV file
# Given start/end timestamps (from STEP 5), extract the audio
# slice and save it as a separate WAV file. We also:
# - Resample to 16kHz (what Whisper expects)
# - Convert stereo to mono (single channel)
# - Add 0.1s padding on each side to avoid cutting off speech
# ============================================================
def cut_audio_segment(wav_path, start_sec, end_sec, output_path, sample_rate=16000):
    """Cut a segment from a WAV file and save it."""
    waveform, sr = torchaudio.load(wav_path)

    # Resample to 16kHz if needed
    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(sr, sample_rate)(waveform)
        sr = sample_rate

    # Stereo → mono (average both channels)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    start_frame = int(start_sec * sr)
    end_frame = int(end_sec * sr)

    # Add 100ms padding on each side to avoid clipping speech edges
    padding = int(0.1 * sr)
    start_frame = max(0, start_frame - padding)
    end_frame = min(waveform.shape[1], end_frame + padding)

    segment = waveform[:, start_frame:end_frame]
    torchaudio.save(output_path, segment, sr)
    return segment.shape[1] / sr


# ============================================================
# MAIN: Orchestrates the full data preparation pipeline
#
# Overall flow:
#   Raw WAVs + AWS Transcribe JSONs
#     → match by duration
#     → extract word timestamps
#     → segment into 5-30s chunks
#     → cut audio files
#     → write manifest CSV
#
# The output (segments/ + manifest.csv) is what fine_tune.py
# reads to train the model.
# ============================================================
def main():
    print("=" * 60)
    print("Preparing local Dutch call recordings for training")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)

    # Load all AWS Transcribe JSON files
    print("\n[1/5] Loading transcription JSONs...")
    jsons = load_all_jsons(JSON_DIR)
    print(f"  Found {len(jsons)} JSON files")

    # Get the duration of each raw WAV recording
    print("\n[2/5] Reading WAV file durations...")
    wav_durations = get_wav_durations(WAV_DIR)
    print(f"  Found {len(wav_durations)} WAV files")

    # Match each JSON to its WAV by comparing durations
    print("\n[3/5] Matching JSONs to WAVs by duration...")
    matches = match_json_to_wav(jsons, wav_durations)
    print(f"  Matched {len(matches)} files")

    # Filter out recordings with too few words (voicemails, empty calls, etc.)
    MIN_WORDS = 10
    usable = {k: v for k, v in matches.items()
              if len(v["data"]["results"].get("items", [])) >= MIN_WORDS}
    print(f"  Usable (>={MIN_WORDS} words): {len(usable)} files")

    # For each usable recording: extract words → segment → cut audio clips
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

            # Cut the audio segment and save as individual WAV
            duration = cut_audio_segment(wav_path, seg["start"], seg["end"], seg_path)

            # Build one row for the manifest: audio path ↔ transcription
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

    # Write the manifest CSV (pipe-separated) — this is the "table of contents"
    # that fine_tune.py reads to know which audio file maps to which text
    print(f"\n[5/5] Writing manifest to {MANIFEST_PATH}...")
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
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
