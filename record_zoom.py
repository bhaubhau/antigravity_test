import time
import wave
from datetime import datetime

import numpy as np
import pyaudiowpatch as pyaudio

TARGET_RATE = 48000
CHUNK_SIZE = 1024
# False = mixed mono (you + others together)
# True  = stereo split (left = your mic, right = others)
STEREO_SPLIT = False


def get_wasapi_devices(p: pyaudio.PyAudio):
    wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_mic = p.get_device_info_by_index(wasapi_info["defaultInputDevice"])
    default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

    if not default_speakers["isLoopbackDevice"]:
        for loopback in p.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                default_speakers = loopback
                break
        else:
            raise RuntimeError("Could not find a WASAPI loopback device for default speakers.")

    return default_mic, default_speakers


def to_mono_float(raw_bytes: bytes, channels: int) -> np.ndarray:
    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(audio) == 0:
        return audio
    new_len = int(round(len(audio) * dst_rate / src_rate))
    x_old = np.linspace(0, 1, len(audio), endpoint=False)
    x_new = np.linspace(0, 1, new_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def place_chunks_on_timeline(
    chunks: list[tuple[float, bytes]],
    src_rate: int,
    channels: int,
    total_samples: int,
    target_rate: int = TARGET_RATE,
) -> np.ndarray:
    track = np.zeros(total_samples, dtype=np.float32)
    cursor = 0
    gap_tolerance = int(0.05 * target_rate)  # 50 ms

    for timestamp, raw in chunks:
        mono = resample(to_mono_float(raw, channels), src_rate, target_rate)
        expected_start = int(timestamp * target_rate)

        # Jump forward if WASAPI loopback paused during silence
        if expected_start - cursor > gap_tolerance:
            cursor = expected_start

        end = min(cursor + len(mono), total_samples)
        if end > cursor:
            track[cursor:end] += mono[: end - cursor]
            cursor = end

    return track


def record_zoom(output_path: str | None = None):
    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"zoom_recording_{ts}.wav"

    mic_chunks: list[tuple[float, bytes]] = []
    spk_chunks: list[tuple[float, bytes]] = []
    start_time = 0.0

    with pyaudio.PyAudio() as p:
        mic_dev, spk_dev = get_wasapi_devices(p)

        mic_rate = int(mic_dev["defaultSampleRate"])
        mic_channels = max(1, int(mic_dev["maxInputChannels"]))

        spk_rate = int(spk_dev["defaultSampleRate"])
        spk_channels = max(1, int(spk_dev["maxInputChannels"]))

        print(f"Mic      : {mic_dev['name']} ({mic_rate} Hz, {mic_channels} ch)")
        print(f"Speakers : {spk_dev['name']} ({spk_rate} Hz, {spk_channels} ch)")
        print("Recording... Press Ctrl+C to stop.")

        def mic_callback(in_data, frame_count, time_info, status):
            mic_chunks.append((time.monotonic() - start_time, in_data))
            return (None, pyaudio.paContinue)

        def spk_callback(in_data, frame_count, time_info, status):
            spk_chunks.append((time.monotonic() - start_time, in_data))
            return (None, pyaudio.paContinue)

        start_time = time.monotonic()

        mic_stream = p.open(
            format=pyaudio.paInt16,
            channels=mic_channels,
            rate=mic_rate,
            input=True,
            input_device_index=mic_dev["index"],
            frames_per_buffer=CHUNK_SIZE,
            stream_callback=mic_callback,
        )
        spk_stream = p.open(
            format=pyaudio.paInt16,
            channels=spk_channels,
            rate=spk_rate,
            input=True,
            input_device_index=spk_dev["index"],
            frames_per_buffer=CHUNK_SIZE,
            stream_callback=spk_callback,
        )

        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("\nStopping recording...")
        finally:
            duration = time.monotonic() - start_time
            mic_stream.stop_stream()
            spk_stream.stop_stream()
            mic_stream.close()
            spk_stream.close()

    total_samples = int(np.ceil(duration * TARGET_RATE))
    mic_track = place_chunks_on_timeline(mic_chunks, mic_rate, mic_channels, total_samples)
    spk_track = place_chunks_on_timeline(spk_chunks, spk_rate, spk_channels, total_samples)

    if STEREO_SPLIT:
        out = np.stack([mic_track, spk_track], axis=1)
        out_channels = 2
    else:
        out = mic_track + spk_track
        out_channels = 1

    pcm = np.clip(out, -32768, 32767).astype(np.int16)

    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(out_channels)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(TARGET_RATE)
        wf.writeframes(pcm.tobytes())

    print(f"Saved {duration:.1f}s recording to: {output_path}")


if __name__ == "__main__":
    record_zoom()