from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as audio_functional
from transformers import AutoModel, PreTrainedModel

EPSILON = 1e-12
MUSIC_LABEL = "music"

def load_audio(path: Path, sample_rate: int) -> torch.Tensor:
    samples, source_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True,
    )
    waveform = torch.from_numpy(samples).mean(dim=1)
    if not waveform.numel():
        raise ValueError(f"{path} contains no audio samples")
    if source_rate != sample_rate:
        waveform = audio_functional.resample(
            waveform.unsqueeze(0),
            source_rate,
            sample_rate,
        ).squeeze(0)
    return waveform.contiguous()


def normalize_to_unit_peak(waveform: torch.Tensor) -> torch.Tensor:
    peak = waveform.abs().max()
    if peak <= EPSILON:
        return waveform
    return waveform / peak


def pad_to_complete_windows(
    waveform: torch.Tensor,
    window_samples: int,
) -> torch.Tensor:
    padding = (-waveform.numel()) % window_samples
    return F.pad(waveform, (0, padding))

def predict(
    model: torch.nn.Module,
    waveform: torch.Tensor,
    window_samples: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized = normalize_to_unit_peak(waveform)
    padded = pad_to_complete_windows(normalized, window_samples)
    with torch.inference_mode():
        output = model(input_values=padded.unsqueeze(0).to(model.device))
    if output.logits is None:
        raise RuntimeError("The model did not return logits")

    probabilities = output.logits[0].softmax(dim=-1).cpu()
    predictions = probabilities.argmax(dim=-1)
    expected_windows = padded.numel() // window_samples
    if predictions.numel() != expected_windows:
        raise RuntimeError(
            f"Model returned {predictions.numel()} predictions for "
            f"{expected_windows} input windows"
        )
    return padded, predictions, probabilities


class Classifier:
    def __init__(self, model: str, device: str):
        self.model: PreTrainedModel = AutoModel.from_pretrained(
            model,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()

        self.sample_rate: int = self.model.config.sample_rate
        self.window_samples: int = 2 * self.model.config.n_fft

        self.label_names: list[str] = [
            self.model.config.id2label[class_id]
            for class_id in range(self.model.config.num_labels)
        ]
        self.music_id = self.label_names.index(MUSIC_LABEL)

    def _predict(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return predict(
            self.model,
            waveform,
            self.window_samples,
        )

    def predict(self, waveform: torch.Tensor) -> torch.Tensor:
        _, predictions, _ = self._predict(waveform)
        return predictions

    def load_audio(self, audio: Path) -> torch.Tensor:
        return load_audio(audio, self.sample_rate)