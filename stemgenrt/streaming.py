"""CPU inference for the released stereo, hop-128 ONNX model.

This synchronous convenience API allocates memory. Each instance owns one
stream. Use the native host for real-time playback.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np


_MODELS = json.loads(Path(__file__).with_name("streaming_models.json").read_text())
MODEL_SHA256 = _MODELS["current"]["sha256"]
SAMPLE_RATE = 44100
HOP_SAMPLES = 128
SOURCE_ORDER = ("drums", "bass", "vocals", "other")


class StreamingSeparator:
    """Separate float32 audio at 44.1 kHz, preserving every recurrent state.

    Balanced has fifteen states and emits samples at 127-sample alignment.
    The v0.7.0 thirteen-state and v0.6.2 eight-state models remain supported
    with their explicit checksums and 128-sample alignment.
    Custom exports require an explicit checksum and one of these exact ABIs.

    ``process_inline`` returns every raw [4, 2, 128] hop immediately.
    ``process_chunk`` preserves the aligned previous-hop API, including
    a first result of ``None``. Call ``reset`` before switching modes.
    ``flush`` emits the remaining samples and resets the stream.
    """

    def __init__(self, model_path, *, sample_rate=SAMPLE_RATE, expected_sha256=MODEL_SHA256):
        if sample_rate != SAMPLE_RATE:
            raise ValueError("The released model requires 44100 Hz stereo audio")
        if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
                or any(character not in "0123456789abcdef" for character in expected_sha256)):
            raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
        path = Path(model_path)
        model_bytes = path.read_bytes()
        if sha256(model_bytes).hexdigest() != expected_sha256:
            raise ValueError("Model SHA-256 differs from the expected model")

        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.add_session_config_entry("mlas.disable_kleidiai", "1")
        self._session = ort.InferenceSession(
            model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
        )
        actual_inputs = {node.name: tuple(node.shape) for node in self._session.get_inputs()}
        pinned = next((model for model in _MODELS.values()
                       if model["sha256"] == expected_sha256), None)
        contracts = [pinned] if pinned is not None else list(_MODELS.values())
        self._state_shapes = None
        for contract in contracts:
            states = {name: tuple(shape) for name, shape in contract["states"].items()}
            if actual_inputs == {"audio_chunk": (1, 2, 128), **states}:
                self._state_shapes = states
                self._alignment = contract.get("graph_alignment_samples", HOP_SAMPLES)
                break
        if self._state_shapes is None:
            raise ValueError("Model streaming interface differs")
        inputs = {"audio_chunk": (1, 2, 128), **self._state_shapes}
        outputs = {"separated_chunk": (1, 4, 2, 128)}
        outputs.update({"next_" + name: shape for name, shape in self._state_shapes.items()})
        for nodes, expected in ((self._session.get_inputs(), inputs),
                                (self._session.get_outputs(), outputs)):
            actual = {node.name: tuple(node.shape) for node in nodes}
            if len(nodes) != len(expected) or actual != expected or any(node.type != "tensor(float)" for node in nodes):
                raise ValueError("Model streaming interface differs")
        if self._alignment == 127:
            # The raw comparison graph shares these tensor shapes but emits
            # different samples. It cannot be treated as an inline export.
            metadata = self._session.get_modelmeta().custom_metadata_map
            architecture = json.loads(metadata.get("stemgenrt.experimental", "{}")).get("architecture", {})
            if (architecture.get("embedded_inline_output") is not True
                    or architecture.get("graph_alignment_samples") != 127
                    or architecture.get("algorithmic_latency_samples") != 255
                    or architecture.get("added_buffer_samples") != 0):
                raise ValueError("Expected the embedded inline streaming interface")
        self._output_names = list(outputs)
        self.reset()

    @property
    def graph_alignment_samples(self):
        """Leading output samples to discard when using process_inline."""
        return self._alignment

    @property
    def algorithmic_latency_samples(self):
        """One input hop plus graph alignment, excluding host and device I/O."""
        return HOP_SAMPLES + self._alignment

    def reset(self):
        """Clear every state after a seek, input gap, or new audio stream."""
        self._state = {name: np.zeros(shape, dtype=np.float32)
                       for name, shape in self._state_shapes.items()}
        self._mode = None
        self._carry = None

    @staticmethod
    def _audio(audio):
        audio = np.asarray(audio)
        if audio.dtype != np.float32 or audio.ndim != 2 or audio.shape[0] != 2:
            raise ValueError("Audio must be a float32 array with shape [2, samples]")
        if not np.isfinite(audio).all():
            raise ValueError("Audio must contain only finite samples")
        return np.ascontiguousarray(audio)

    def _advance(self, audio, mode):
        try:
            if self._mode is not None and self._mode != mode:
                raise ValueError("Reset before changing streaming mode")
            audio = self._audio(audio)
            if audio.shape[1] != HOP_SAMPLES:
                raise ValueError("A streaming hop requires exactly 128 samples")
            values = self._session.run(
                self._output_names, {"audio_chunk": audio[None], **self._state}
            )
            if not all(np.isfinite(value).all() for value in values):
                raise RuntimeError("Model returned non-finite output or state")
            self._state = dict(zip(self._state_shapes, values[1:]))
            self._mode = mode
            return values[0][0]
        except Exception:
            self.reset()
            raise

    def process_inline(self, audio):
        """Run one stereo hop without an extra output queue or level changes.

        Discard graph_alignment_samples once at startup. Append flush() once
        and remove any padding from the last input hop.
        """
        return self._advance(audio, "inline")

    def process_chunk(self, audio):
        """Return the previous complete aligned hop, or None during startup."""
        pending = self._mode is not None
        wave = self._advance(audio, "aligned")
        if self._alignment == HOP_SAMPLES:
            return wave if pending else None
        # Balanced already emits the first sample of the current input hop.
        # Keep it for the next aligned block instead of discarding it.
        previous = self._carry
        self._carry = wave[..., self._alignment:].copy()
        if previous is None:
            return None
        return np.concatenate((previous, wave[..., :self._alignment]), axis=-1)

    def flush(self):
        """Emit the last aligned hop or the inline tail, then clear state.

        Returns None for an empty stream or a repeated flush. Trim the result
        to the real input length if the caller padded the final input hop.
        """
        if self._mode is None:
            return None
        try:
            silence = np.zeros((2, HOP_SAMPLES), dtype=np.float32)
            if self._mode == "inline":
                return self.process_inline(silence)[..., :self._alignment]
            return self.process_chunk(silence)
        finally:
            self.reset()

    def separate(self, audio):
        """Render a complete [2, T] clip to aligned [4, 2, T] stem audio.

        Starts from zero state, pads a partial final hop, flushes exactly once,
        and removes padding. Empty clips return shape [4, 2, 0].
        """
        self.reset()
        try:
            audio = self._audio(audio)
            frames = audio.shape[1]
            if frames == 0:
                return np.empty((4, 2, 0), dtype=np.float32)
            rendered = []
            for offset in range(0, frames, HOP_SAMPLES):
                chunk = audio[:, offset:offset + HOP_SAMPLES]
                if chunk.shape[1] < HOP_SAMPLES:
                    chunk = np.pad(chunk, ((0, 0), (0, HOP_SAMPLES - chunk.shape[1])))
                rendered.append(self.process_inline(chunk))
            rendered.append(self.flush())
            return np.concatenate(rendered, axis=-1)[..., self._alignment:self._alignment + frames]
        finally:
            self.reset()
