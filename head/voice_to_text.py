import os

import numpy as np
import soundfile as sf
import torch
import torchaudio
import webrtcvad
from faster_whisper import WhisperModel
from pydub import AudioSegment
from scipy.signal import butter, sosfilt


# ================== CUDA CHECK ==================
def check_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("❌ CUDA не доступна. Whisper НЕ працює на GPU.")
    print("✅ GPU найден:", torch.cuda.get_device_name(0))


# ================== DSP: band-pass filter (SOS) ==================
def bandpass_filter(data, sr, low=80, high=7800, order=5):
    nyq = sr * 0.5
    low /= nyq
    high /= nyq
    sos = butter(order, [low, high], btype="band", output="sos")
    return sosfilt(sos, data)


# ================== VAD FIRST ==================
def remove_silence(input_path, output_path="vad.wav"):
    print("🔇 Удаляю тишину (webrtcvad)...")

    vad = webrtcvad.Vad(2)
    audio, sr = sf.read(input_path)

    if sr != 16000:
        raise ValueError("VAD требует 16 kHz")

    frame_ms = 30
    frame_len = int(sr * frame_ms / 1000)
    voiced = []

    for i in range(0, len(audio), frame_len):
        frame = audio[i : i + frame_len]
        if len(frame) < frame_len:
            break
        pcm = (frame * 32768).astype(np.int16).tobytes()
        if vad.is_speech(pcm, sr):
            voiced.extend(frame)

    sf.write(output_path, np.array(voiced), sr)
    return output_path


# ================== Preprocess ==================
def preprocess_audio(input_path, output_path="clean.wav"):
    print("🎛 Предобработка (DSP + resample)...")

    audio, sr = sf.read(input_path)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        audio = torchaudio.functional.resample(
            torch.from_numpy(audio), sr, 16000
        ).numpy()
        sr = 16000

    audio = bandpass_filter(audio, sr)
    audio = audio / (np.max(np.abs(audio)) + 1e-9)

    sf.write(output_path, audio, sr)
    return output_path


# ================== Auto WAV ==================
def ensure_wav(input_path):
    if input_path.lower().endswith(".wav"):
        return input_path

    print("🎵 Конвертирую в WAV 16 kHz mono...")
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export("converted.wav", format="wav")
    return "converted.wav"


# ================== Split (3 min chunks) ==================
def split_audio(path, chunk_ms=3 * 60 * 1000):
    audio = AudioSegment.from_wav(path)
    chunks = []

    for i in range(0, len(audio), chunk_ms):
        chunk = audio[i : i + chunk_ms]
        name = f"chunk_{i // chunk_ms}.wav"
        chunk.export(name, format="wav")
        chunks.append(name)

    return chunks


# ================== MAIN ==================
def main():
    print("=== ⚡ FAST Whisper GPU Pipeline ===")

    check_cuda()

    audio_path = input("Введи путь к файлу: ")
    if not os.path.exists(audio_path):
        print("Файл не найден!")
        return

    wav = ensure_wav(audio_path)
    vad_audio = remove_silence(wav)
    processed = preprocess_audio(vad_audio)

    chunks = split_audio(processed)
    print(f"🔹 Частей: {len(chunks)}")

    print("🚀 Загружаю faster-whisper (GPU)...")
    model = WhisperModel(
        "medium",  # или "large"
        device="cuda",
        compute_type="float16",
    )

    full_text = ""

    for i, chunk in enumerate(chunks):
        print(f"🎧 Распознаю {i + 1}/{len(chunks)}")

        segments, _ = model.transcribe(chunk, language="ru", vad_filter=False)

        for seg in segments:
            full_text += seg.text + " "

        os.remove(chunk)

    print("\n--- 📝 РЕЗУЛЬТАТ ---")
    print(full_text)

    if input("Сохранить? (y/n): ").lower() == "y":
        with open("recognized_text.txt", "w", encoding="utf-8") as f:
            f.write(full_text)


if __name__ == "__main__":
    main()
