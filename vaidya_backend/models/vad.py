# models/vad.py — Silero VAD v5 wrapper using ONNX Runtime
# v5 API: inputs = [input, state, sr], outputs = [output, stateN]
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import SAMPLE_RATE, VAD_THRESHOLD, VAD_MODEL_PATH


class SileroVAD:
    """
    Voice Activity Detection using Silero VAD v5 ONNX model.

    Model is at: vaidya_backend/models/silero_vad.onnx
    Download: see README.md setup instructions.

    Usage:
        vad = SileroVAD()
        prob = vad.predict(audio_numpy)  # float 0..1
        is_speech = prob >= VAD_THRESHOLD
    """

    WINDOW_SIZE = 512  # samples at 16kHz — internal Silero v5 frame size

    def __init__(self, model_path: str = None):
        import onnxruntime as ort

        self.model_path = model_path or VAD_MODEL_PATH
        self.sample_rate = SAMPLE_RATE
        self.threshold = VAD_THRESHOLD
        self._session = None

        # v5 stateful hidden state: shape [2, batch, 128]
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Silero VAD model not found at '{self.model_path}'.\n"
                "Download it:\n"
                "  python -c \"import requests; open('vaidya_backend/models/silero_vad.onnx','wb')"
                ".write(requests.get('https://github.com/snakers4/silero-vad/raw/master/"
                "src/silero_vad/data/silero_vad.onnx').content)\""
            )

        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # Silence ONNX Runtime verbose logs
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
                   Expected: 16kHz mono, up to 30 seconds = 480,000 samples

        Returns:
            float: max speech probability across all windows.
                   >= VAD_THRESHOLD → speech present in this chunk.
        """
        # Normalize to float32 and ensure [-1.0, 1.0] range
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if np.abs(audio).max() > 1.0:
            audio = audio / 32768.0

        probs = []
        sr_tensor = np.array(self.sample_rate, dtype=np.int64)

        for i in range(0, len(audio) - self.WINDOW_SIZE + 1, self.WINDOW_SIZE):
            chunk = audio[i : i + self.WINDOW_SIZE]
            if len(chunk) < self.WINDOW_SIZE:
                break

            # v5 API: input shape is [batch=1, samples=512]
            chunk_input = chunk[np.newaxis, :]  # (1, 512)

            ort_inputs = {
                "input": chunk_input,
                "state": self._state,
                "sr": sr_tensor,
            }

            out_prob, out_state = self._session.run(["output", "stateN"], ort_inputs)
            self._state = out_state
            probs.append(float(out_prob.squeeze()))

        if not probs:
            return 0.0

        # Use max — if ANY 512-sample window has speech, the chunk has speech
        return float(np.max(probs))

    def reset(self):
        """Reset hidden state between sessions."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)

    def is_speech(self, audio: np.ndarray) -> bool:
        """Convenience wrapper — returns bool."""
        return self.predict(audio) >= self.threshold
