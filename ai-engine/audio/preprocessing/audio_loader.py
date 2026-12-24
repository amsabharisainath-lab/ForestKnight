
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


class AudioLoader:
    """
    ForestKnight audio ingestion and preprocessing.

    Preserves the original recording and produces
    standardized audio for downstream models.
    """

    def __init__(
        self,
        target_sr: int = 32000,
        window_seconds: int = 5,
        overlap_seconds: int = 0,
    ):
        self.target_sr = target_sr
        self.window_seconds = window_seconds
        self.overlap_seconds = overlap_seconds

        if target_sr <= 0:
            raise ValueError("Sample rate must be positive.")

        if window_seconds <= 0:
            raise ValueError("Window duration must be positive.")

        if not 0 <= overlap_seconds < window_seconds:
            raise ValueError("Invalid overlap duration.")

    def load_audio(self, file_path: str):
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        audio, original_sr = sf.read(
            path,
            dtype="float32",
            always_2d=True,
        )

        # Convert stereo/multichannel audio to mono.
        audio = np.mean(audio, axis=1)

        if not np.isfinite(audio).all():
            raise ValueError("Audio contains invalid values.")

        original_duration = len(audio) / original_sr

        if original_sr != self.target_sr:
            audio = librosa.resample(
                audio,
                orig_sr=original_sr,
                target_sr=self.target_sr,
            )

        return {
            "audio": audio.astype(np.float32),
            "sample_rate": self.target_sr,
            "original_sample_rate": original_sr,
            "duration": original_duration,
            "source": str(path),
        }

    def create_windows(self, audio: np.ndarray):
        window_size = self.target_sr * self.window_seconds

        hop_size = self.target_sr * (
            self.window_seconds - self.overlap_seconds
        )

        windows = []

        for start in range(0, len(audio), hop_size):
            end = start + window_size

            segment = audio[start:end]

            if len(segment) == 0:
                break

            # Track genuine audio before padding.
            valid_samples = len(segment)
            valid_duration_seconds = valid_samples / self.target_sr

            # Pad the final incomplete window for model compatibility.
            if valid_samples < window_size:
                segment = np.pad(
                    segment,
                    (0, window_size - valid_samples),
                )

            windows.append({
                "start_seconds": start / self.target_sr,
                "end_seconds": min(
                    end / self.target_sr,
                    len(audio) / self.target_sr,
                ),
                "valid_samples": valid_samples,
                "valid_duration_seconds": valid_duration_seconds,
                "audio": segment.astype(np.float32),
            })

            if end >= len(audio):
                break

        return windows

    def process(self, file_path: str):
        recording = self.load_audio(file_path)

        windows = self.create_windows(recording["audio"])

        return {
            "metadata": {
                "source": recording["source"],
                "sample_rate": recording["sample_rate"],
                "original_sample_rate": recording[
                    "original_sample_rate"
                ],
                "duration": recording["duration"],
                "window_count": len(windows),
            },
            "windows": windows,
        }
