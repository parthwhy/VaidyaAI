# models/vad.py — Silero VAD wrapper using ONNX Runtime
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import SAMPLE_RATE, VAD_THRESHOLD, VAD_MODEL_PATH


class SileroVAD:
    """
    Voice Activity Detection using Silero VAD ONNX model.

    Download the model first:
      wget https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx \\
           -O models/silero_vad.onnx

    Usage:
        vad = SileroVAD()
        prob = vad.predict(audio_numpy)  # float 0..1
        is_speech = prob >= VAD_THRESHOLD
    """

    def __init__(self, model_path: str = None):
        import onnxruntime as ort

        self.model_path = model_path or VAD_MODEL_PATH
        self.sample_rate = SAMPLE_RATE
        self.threshold = VAD_THRESHOLD
        self._session = None
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Silero VAD model not found at '{self.model_path}'.\n"
                "Download it with:\n"
                "  wget https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx "
                f"-O {self.model_path}"
            )

        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # Silence ONNX Runtime logs
        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, audio: np.ndarray) -> float:
        """
        Return speech probability (0.0 – 1.0) for the given audio chunk.

        Args:
            audio: numpy float32 array, shape (N,), values in [-1.0, 1.0]
                   Expected: 16kHz mono, ~30 seconds = 480,000 samples

        Returns:
            float: speech probability. >= VAD_THRESHOLD → speech present
        """
        # Silero VAD processes in 512-sample windows at 16kHz
        window_size = 512
        probs = []

        # Normalize to float32 if needed
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Ensure values are in [-1.0, 1.0]
        if audio.max() > 1.0 or audio.min() < -1.0:
            audio = audio / 32768.0

        # Process each window and average
        for i in range(0, len(audio) - window_size, window_size):
            chunk = audio[i : i + window_size]
            if len(chunk) < window_size:
                break

            chunk = chunk[np.newaxis, :]  # shape: (1, 512)

            ort_inputs = {
                "input": chunk,
                "sr": np.array(self.sample_rate, dtype=np.int64),
                "h": self._h,
                "c": self._c,
            }
            out = self._session.run(["output", "hn", "cn"], ort_inputs)
            prob = float(out[0].squeeze())
            self._h = out[1]
            self._c = out[2]
            probs.append(prob)

        if not probs:
            return 0.0

        # Use max instead of mean — if ANY window is speech, the chunk has speech
        return float(np.max(probs))

    def reset(self):
        """Reset LSTM hidden state between sessions."""
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def is_speech(self, audio: np.ndarray) -> bool:
        """Convenience wrapper — returns bool."""
        return self.predict(audio) >= self.threshold
