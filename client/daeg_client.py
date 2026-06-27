"""
client/daeg_client.py — DAEG PURE Client Library
Hybrid mode: remote (Trial) | local (Premium)

Drop-in replacement for torch.optim.Optimizer.

Usage — remote (Trial):
    optimizer = DAEGOptimizer(
        model.parameters(),
        api_key="dt_...",
        server_url="https://api.daeg-pure.ai",
        mode="remote",
        daeg_config={...},
    )

Usage — local (Premium, requires compiled daeg_core binary):
    optimizer = DAEGOptimizer(
        model.parameters(),
        api_key="dp_...",
        server_url="https://api.daeg-pure.ai",
        mode="local",
        daeg_config={...},
    )

Usage — auto (selects mode by model size):
    optimizer = DAEGOptimizer(
        model.parameters(),
        api_key="...",
        server_url="https://api.daeg-pure.ai",
        mode="auto",   # remote if n_params <= 1M, else local
    )
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Any, Iterable, Optional

import numpy as np
import requests
import torch
from torch.optim import Optimizer

# ── Constants ─────────────────────────────────────────────────────────────────

_REMOTE_PARAM_LIMIT = 1_000_000   # Trial tier HTTP limit
_TELEMETRY_SYNC_EVERY = 50        # steps between telemetry pushes (local mode)
_DEFAULT_TIMEOUT = 10.0           # seconds per HTTP request
_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF  = 0.5             # seconds

_DEFAULT_CONFIG = {
    "phi":                 1.61803398875,
    "delta_max":           1.0,
    "eta":                 0.5,
    "T_p":                 100.0,
    "base_lr":             0.01,
    "mu":                  0.9,
    "lambda_rubber":       1.0,
    "beta_rubber":         0.95,
    "tau_m":               100.0,
    "xi":                  0.3,
    "lambda_conf":         0.7,
    "vanishing_threshold": 1e-6,
    "total_steps":         0,
}


# ── Local engine import (Premium) ─────────────────────────────────────────────

def _load_local_engine():
    """
    Load the Cython-compiled DAEG core binary.

    Distribution: Premium users receive a compiled .pyd/.so wheel.
    The binary is located next to this file as daeg_core_compiled.*.so
    (Linux/Mac) or daeg_core_compiled.*.pyd (Windows).

    Falls back to the pure-Python engine with a deprecation warning if
    the binary is not found — useful during development.
    """
    try:
        from daeg_core_compiled import DAEGPort  # type: ignore
        return DAEGPort
    except ImportError:
        pass

    # Development fallback: pure-Python numpy engine
    warnings.warn(
        "Compiled DAEG core binary not found. "
        "Falling back to pure-Python engine (not for production). "
        "Install the Premium wheel: pip install daeg-core-compiled",
        RuntimeWarning,
        stacklevel=3,
    )
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from daeg._engine import DAEGPort  # type: ignore
        return DAEGPort
    except ImportError as e:
        raise ImportError(
            "Could not load any DAEG core engine. "
            "Ensure the compiled binary or source package is installed."
        ) from e


# ── HTTP helper ───────────────────────────────────────────────────────────────

class _APIClient:
    """Thin HTTP wrapper around the DAEG PURE API."""

    def __init__(self, server_url: str, api_key: str, timeout: float = _DEFAULT_TIMEOUT):
        self.base   = server_url.rstrip("/")
        self.headers = {
            "X-API-Key":   api_key,
            "Content-Type": "application/json",
        }
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def _post(self, path: str, payload: dict, retries: int = _RETRY_ATTEMPTS) -> dict:
        url = f"{self.base}{path}"
        last_exc: Exception = RuntimeError("No attempts made")
        for attempt in range(retries):
            try:
                resp = self.session.post(url, json=payload, timeout=self.timeout)
                if resp.status_code == 429:
                    data = resp.json()
                    raise RuntimeError(
                        f"Rate limit reached: {data.get('detail', 'upgrade to Premium')}"
                    )
                if resp.status_code == 413:
                    data = resp.json()
                    raise RuntimeError(
                        f"Model too large for Trial tier: {data.get('detail', '')}"
                    )
                resp.raise_for_status()
                return resp.json()
            except (requests.ConnectionError, requests.Timeout) as e:
                last_exc = e
                if attempt < retries - 1:
                    time.sleep(_RETRY_BACKOFF * (attempt + 1))
        raise ConnectionError(
            f"DAEG API unreachable after {retries} attempts: {last_exc}"
        ) from last_exc

    def _get(self, path: str) -> dict:
        resp = self.session.get(f"{self.base}{path}", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def create_session(self, api_key: str, config: dict) -> str:
        data = self._post("/session/start", {"api_key": api_key, "config": config})
        return data["session_id"]

    def end_session(self, session_id: str) -> None:
        try:
            self._post("/session/end", {"session_id": session_id})
        except Exception:
            pass  # best-effort on cleanup

    def modulate(
        self,
        session_id: str,
        gradients: list[dict],
        probs: list[float],
        loss: float,
        rhythm: float,
    ) -> dict:
        return self._post("/modulate", {
            "session_id": session_id,
            "gradients":  gradients,
            "probs":       probs,
            "loss":        loss,
            "rhythm":      rhythm,
        })

    def push_telemetry(self, session_id: str, points: list[dict]) -> None:
        try:
            self._post("/telemetry", {"session_id": session_id, "points": points})
        except Exception:
            pass  # telemetry is non-critical


# ── Main optimizer ─────────────────────────────────────────────────────────────

class DAEGOptimizer(Optimizer):
    """
    DAEG PURE drop-in PyTorch Optimizer.

    Modes
    -----
    remote  Trial tier. Gradients serialised and sent to the API server.
            Full DAEG pipeline runs server-side. Suitable for models ≤1M params.

    local   Premium tier. A compiled Cython binary runs the full pipeline
            locally — zero network latency per training step. The API is
            contacted only at session start (key validation) and every
            `telemetry_sync_every` steps (metrics upload).

    auto    Selects remote if total_params ≤ 1M, else local.

    Parameters
    ----------
    params          : model.parameters() iterable
    api_key         : str  — X-API-Key header value
    server_url      : str  — DAEG PURE API base URL
    mode            : 'remote' | 'local' | 'auto'
    daeg_config     : dict — DAEG hyper-parameters (see _DEFAULT_CONFIG)
    total_steps     : int  — total training steps for R4 warmup schedule
    telemetry_sync_every : int — local-mode telemetry flush interval
    timeout         : float — HTTP timeout in seconds
    """

    def __init__(
        self,
        params: Iterable,
        api_key: str,
        server_url: str,
        mode: str = "auto",
        daeg_config: Optional[dict] = None,
        total_steps: int = 0,
        telemetry_sync_every: int = _TELEMETRY_SYNC_EVERY,
        timeout: float = _DEFAULT_TIMEOUT,
    ):
        # Merge user config with defaults
        cfg = {**_DEFAULT_CONFIG, **(daeg_config or {})}
        cfg["total_steps"] = total_steps

        defaults = {"lr": cfg["base_lr"], "daeg_config": cfg}
        super().__init__(params, defaults)

        self._api_key     = api_key
        self._server_url  = server_url
        self._cfg         = cfg
        self._tele_every  = telemetry_sync_every
        self._timeout     = timeout
        self._step_count  = 0
        self._total_steps = total_steps

        # Detect mode
        n_params = sum(
            p.numel() for group in self.param_groups for p in group["params"]
        )
        if mode == "auto":
            mode = "remote" if n_params <= _REMOTE_PARAM_LIMIT else "local"
        if mode not in ("remote", "local"):
            raise ValueError(f"mode must be 'remote', 'local', or 'auto'; got '{mode}'")
        self._mode = mode

        # HTTP client (always needed: session init + telemetry)
        self._http = _APIClient(server_url, api_key, timeout)

        # Local engine (Premium)
        self._local_daeg = None
        if self._mode == "local":
            DAEGPort = _load_local_engine()
            local_cfg = self._build_local_cfg()
            self._local_daeg = DAEGPort(local_cfg)

        # Start server session (validates key, initialises server-side state)
        self._session_id = self._http.create_session(api_key, cfg)

        # Telemetry buffer (local mode)
        self._tele_buffer: list[dict] = []

        # Last known metrics
        self.metrics: dict[str, Any] = {
            "cognitive_state": "BALANCE",
            "auto_lambda":     cfg["lambda_rubber"],
            "gamma_step":      1.0,
            "balance_factor":  0.0,
            "warmup_active":   total_steps > 0,
        }

    def _build_local_cfg(self) -> dict:
        c = self._cfg
        return {
            "meta_regulator": {
                "phi": c["phi"], "delta_max": c["delta_max"], "eta": c["eta"],
            },
            "model_params": {
                "vanishing_threshold": c["vanishing_threshold"],
                "mu":           c["mu"],
                "lambda_conf":  c["lambda_conf"],
                "base_lr":      c["base_lr"],
            },
            "rubber_params":  {"beta": c["beta_rubber"], "lambda_rubber": c["lambda_rubber"]},
            "phi_pi_params":  {"T_p": c["T_p"]},
            "states":         {"theta_pride": 0.8, "theta_fool": 0.3, "epsilon_loss": 0.01},
            "memory_system":  {
                "m_0": 0.1, "tau_m": c["tau_m"], "xi": c["xi"], "t_0": 1.0,
            },
            "training":       {"total_steps": c["total_steps"]},
        }

    # ── Public API ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def step(
        self,
        probs: Optional[torch.Tensor] = None,
        loss: Optional[float] = None,
        closure=None,
    ):
        """
        Perform one optimisation step.

        Args:
            probs : batch-mean softmax probabilities [N_classes] — required for
                    full bio-mimetic modulation; falls back to uniform if None.
            loss  : scalar loss value for this batch — required; falls back to 0.0.
            closure : optional re-evaluation closure (standard PyTorch API)
        """
        if closure is not None:
            with torch.enable_grad():
                loss_tensor = closure()
            loss = loss_tensor.item() if loss is None else loss

        loss   = float(loss) if loss is not None else 0.0
        rhythm = self._rhythm()

        # Build probs fallback
        if probs is None:
            probs_np = None  # handled per-mode below
        else:
            probs_np = probs.detach().cpu().float().mean(dim=0).numpy() \
                if probs.dim() > 1 else probs.detach().cpu().float().numpy()

        if self._mode == "remote":
            self._step_remote(probs_np, loss, rhythm)
        else:
            self._step_local(probs_np, loss, rhythm)

        self._step_count += 1

    def close(self) -> None:
        """Release the server session. Call at end of training."""
        if self._tele_buffer:
            self._flush_telemetry()
        self._http.end_session(self._session_id)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ── Context manager support ────────────────────────────────────────────────

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ── Remote step ───────────────────────────────────────────────────────────

    def _step_remote(self, probs_np, loss: float, rhythm: float) -> None:
        """Serialise gradients → POST /modulate → apply returned modulations."""
        grad_payloads = []
        param_map     = {}   # key → (param tensor, grad shape)

        for group in self.param_groups:
            lr = group.get("lr", self._cfg["base_lr"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                key   = str(id(p))
                flat  = p.grad.detach().cpu().float().numpy().ravel()
                grad_payloads.append({
                    "key":    key,
                    "values": flat.tolist(),
                    "shape":  list(p.grad.shape),
                })
                param_map[key] = (p, lr)

        if not grad_payloads:
            return

        if probs_np is None:
            probs_np  = np.full(10, 0.1)  # uniform fallback (10 classes default)

        response = self._http.modulate(
            session_id=self._session_id,
            gradients=grad_payloads,
            probs=probs_np.tolist(),
            loss=loss,
            rhythm=rhythm,
        )

        # Apply modulated gradients
        for mod in response["gradients"]:
            if mod["key"] not in param_map:
                continue
            p, lr = param_map[mod["key"]]
            mod_flat = np.array(mod["values"], dtype=np.float32)
            mod_grad = torch.from_numpy(
                mod_flat.reshape(mod["shape"])
            ).to(p.device)
            p.data.add_(mod_grad, alpha=-lr)

        # Update live metrics
        self.metrics = response["metrics"]

    # ── Local step ────────────────────────────────────────────────────────────

    def _step_local(self, probs_np, loss: float, rhythm: float) -> None:
        """Run modulation locally via compiled binary; push telemetry periodically."""
        daeg = self._local_daeg

        if probs_np is None:
            probs_np = np.full(10, 0.1)

        for group in self.param_groups:
            lr = group.get("lr", self._cfg["base_lr"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                key      = str(id(p))
                flat_in  = p.grad.detach().cpu().float().numpy().ravel().astype(np.float64)
                flat_out = daeg.modulate(flat_in, probs_np, loss, rhythm, key)
                mod_grad = torch.from_numpy(
                    flat_out.astype(np.float32).reshape(p.grad.shape)
                ).to(p.device)
                p.data.add_(mod_grad, alpha=-lr)

        # Collect live metrics from local engine
        self.metrics = {
            "cognitive_state": daeg.current_state,
            "auto_lambda":     float(daeg.auto_lambda),
            "gamma_step":      float(daeg.gamma_step),
            "balance_factor":  float(daeg.balance_factor),
            "warmup_active":   daeg.global_step <= daeg.warmup_steps,
        }

        # Buffer telemetry for async push
        self._tele_buffer.append({
            "step":            self._step_count,
            "cognitive_state": daeg.current_state,
            "auto_lambda":     float(daeg.auto_lambda),
            "gamma_step":      float(daeg.gamma_step),
            "balance_factor":  float(daeg.balance_factor),
            "loss":            loss,
        })

        if len(self._tele_buffer) >= self._tele_every:
            self._flush_telemetry()

    def _flush_telemetry(self) -> None:
        if not self._tele_buffer:
            return
        self._http.push_telemetry(self._session_id, self._tele_buffer)
        self._tele_buffer.clear()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _rhythm(self) -> float:
        if self._total_steps > 0:
            return min(1.0, (self._step_count + 1) / self._total_steps)
        return min(1.0, (self._step_count + 1) / 1000.0)

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def cognitive_state(self) -> str:
        return self.metrics.get("cognitive_state", "BALANCE")

    @property
    def auto_lambda(self) -> float:
        return float(self.metrics.get("auto_lambda", 1.0))

    @property
    def gamma_step(self) -> float:
        return float(self.metrics.get("gamma_step", 1.0))

    # ── Fisher helpers (local Premium only) ───────────────────────────────────

    def accumulate_fisher(self) -> None:
        """
        Accumulate Fisher information from current .grad tensors.
        Call once per batch during Task A training (continual learning).
        Requires local mode (Premium).
        """
        if self._mode != "local" or self._local_daeg is None:
            warnings.warn("Fisher accumulation requires local (Premium) mode.", stacklevel=2)
            return
        grads = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    key        = str(id(p))
                    grads[key] = p.grad.detach().cpu().numpy().ravel().astype(np.float64)
        self._local_daeg.accumulate_fisher(grads)

    def finalise_task(self) -> None:
        """
        Finalise Fisher snapshot after Task A.
        Enables catastrophic-forgetting protection during Task B.
        Requires local mode (Premium).
        """
        if self._mode != "local" or self._local_daeg is None:
            warnings.warn("Fisher finalisation requires local (Premium) mode.", stacklevel=2)
            return
        weights = {}
        for group in self.param_groups:
            for p in group["params"]:
                key          = str(id(p))
                weights[key] = p.data.detach().cpu().numpy().ravel().astype(np.float64)
        self._local_daeg.finalise_task(weights)
