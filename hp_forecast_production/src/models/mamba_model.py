"""
Mamba model definition and inference for heat pump power forecasting.

``MambaBlock`` is a pure-PyTorch port of the reference selective state-space
block (``mamba_ssm.Mamba`` + ``selective_scan_ref``), so checkpoints trained
with ``mamba-ssm`` load unchanged and no CUDA kernels are required.
"""
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)


class MambaBlock(nn.Module):
    """Selective state-space (Mamba) block: conv -> selective scan -> gating."""

    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank or math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model) -> (batch, seq_len, d_model)."""
        _, seq_len, _ = x.shape
        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)

        # Causal depthwise convolution (drop the right padding).
        x_conv = self.conv1d(x_in.transpose(1, 2))[:, :, :seq_len]
        u = F.silu(x_conv).transpose(1, 2)  # (B, L, d_inner)

        # Input-dependent SSM parameters (the "selective" part).
        dt, B, C = torch.split(
            self.x_proj(u), [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt))  # (B, L, d_inner), bias included
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)

        y = self._selective_scan(u, delta, A, B, C)
        y = y + u * self.D
        y = y * F.silu(z)
        return self.out_proj(y)

    @staticmethod
    def _selective_scan(u, delta, A, B, C) -> torch.Tensor:
        """h_t = exp(dt*A) h_{t-1} + dt*B_t*u_t ;  y_t = C_t . h_t  (sequential scan)."""
        batch, seq_len, d_inner = u.shape
        d_state = A.shape[1]
        h = u.new_zeros(batch, d_inner, d_state)
        ys = []
        for t in range(seq_len):
            dt_t = delta[:, t]  # (B, d_inner)
            dA = torch.exp(dt_t.unsqueeze(-1) * A)  # (B, d_inner, d_state)
            dBu = dt_t.unsqueeze(-1) * B[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)
            h = dA * h + dBu
            ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
        return torch.stack(ys, dim=1)


class MambaForecastModel(nn.Module):
    """Mamba regressor: sequence of features -> power at the step after the window."""

    def __init__(
        self,
        input_dim: int = 9,
        hidden_dim: int = 128,
        num_layers: int = 2,
        output_dim: int = 1,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                MambaBlock(d_model=hidden_dim, d_state=d_state, d_conv=d_conv, expand=expand)
                for _ in range(num_layers)
            ]
        )
        # Layout matches the checkpoint: head.0 LayerNorm, head.1 Linear, head.3 Linear.
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, input_dim) -> (batch,) prediction for the next step."""
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h[:, -1, :]).squeeze(-1)


class ModelInference:
    """Load the checkpoint and run inference."""

    def __init__(self, model_path: Optional[Path] = None, device: Optional[str] = None):
        self.model_path = Path(model_path) if model_path else settings.model_path
        self.device = device or settings.device
        self.model: Optional[MambaForecastModel] = None
        self.is_loaded = False
        self.metadata: dict = {}
        self.feature_names: list = []
        self.seq_len: int = 96

    def load_model(self) -> None:
        """Load model weights from checkpoint (raises on any inconsistency)."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        logger.info("loading_model", path=str(self.model_path))
        try:
            checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
        except Exception:
            # Older checkpoints may contain non-tensor python objects.
            checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=False)

        config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
        if config.get("model_type", "mamba") != "mamba":
            raise ValueError(f"Checkpoint holds a '{config.get('model_type')}' model, expected 'mamba'")

        model = MambaForecastModel(
            input_dim=config.get("input_dim", 9),
            hidden_dim=config.get("hidden_dim", 128),
            num_layers=config.get("num_layers", 2),
            output_dim=1,
            d_state=config.get("d_state", 16),
            d_conv=config.get("d_conv", 4),
            expand=config.get("expand", 2),
        )
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device).eval()

        self.model = model
        self.metadata = checkpoint.get("training_metadata", {}) if isinstance(checkpoint, dict) else {}
        self.feature_names = list(checkpoint.get("feature_names", [])) if isinstance(checkpoint, dict) else []
        self.seq_len = int(self.metadata.get("seq_len", 96))
        self.is_loaded = True
        logger.info(
            "model_loaded_successfully",
            rmse=self.metadata.get("rmse"),
            mae=self.metadata.get("mae"),
            r2=self.metadata.get("r2"),
        )

    @torch.no_grad()
    def predict(self, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """X: (n_windows, seq_len, n_features) scaled features -> (n_windows,) power in kW."""
        if not self.is_loaded:
            self.load_model()

        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(f"Expected a 3-D array (windows, seq_len, features), got shape {X.shape}")
        if X.shape[-1] != self.model.input_dim:
            raise ValueError(
                f"Model expects {self.model.input_dim} features, got {X.shape[-1]}. "
                "Refusing to pad or truncate features silently."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("Model input contains NaN/Inf")

        tensor = torch.from_numpy(X)
        out = []
        for i in range(0, len(tensor), batch_size):
            batch = tensor[i : i + batch_size].to(self.device)
            out.append(self.model(batch).cpu().numpy())
        result = np.concatenate(out, axis=0)
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("Model produced non-finite output (inputs far outside the training range?)")
        return result

    def predict_single_sequence(self, X: np.ndarray) -> float:
        """X: (seq_len, n_features) -> predicted power (kW) for the next step."""
        return float(self.predict(np.asarray(X)[np.newaxis, :, :])[0])
