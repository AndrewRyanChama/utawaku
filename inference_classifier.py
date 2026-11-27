from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as audio_functional
from torchcodec.decoders import AudioDecoder
from transformers import AutoModel, PreTrainedModel

EPSILON = 1e-12
MUSIC_LABEL = "music"


def load_audio(path: Path, sample_rate: int, device: torch.device) -> torch.Tensor:
    decoder = AudioDecoder(path, sample_rate=sample_rate, num_channels=1)
    return decoder.get_all_samples().data.squeeze(0)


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


def predict_chunked(
    model: torch.nn.Module,
    waveform: torch.Tensor,
    window_samples: int,
    chunk_steps: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized = normalize_to_unit_peak(waveform)
    padded = pad_to_complete_windows(normalized, window_samples)

    total_steps = padded.numel() // window_samples
    context = 2 + (model.config.kernel_size // 2) * sum(model.config.tcn_dilations)

    probability_parts = []
    with torch.inference_mode():
        for start in range(0, total_steps, chunk_steps):
            print("doing a chunk")
            stop = min(start + chunk_steps, total_steps)

            # Read neighboring audio wherever it exists in the padded recording.
            read_start = max(0, start - context)
            read_stop = min(total_steps, stop + context)
            audio = padded[read_start * window_samples : read_stop * window_samples]

            output = model(input_values=audio.unsqueeze(0).to(model.device))

            kept_logits = output.logits[0, start - read_start : stop - read_start]
            probability_parts.append(kept_logits.softmax(dim=-1).cpu())

    probabilities = torch.cat(probability_parts, dim=0)
    predictions = probabilities.argmax(dim=-1)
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

    def _predict(
        self, waveform: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return predict_chunked(
            self.model,
            waveform,
            self.window_samples,
        )

    def predict(self, waveform: torch.Tensor) -> torch.Tensor:
        _, predictions, _ = self._predict(waveform)
        return predictions

    def load_audio(self, audio: Path) -> torch.Tensor:
        return load_audio(audio, self.sample_rate, self.model.device)
