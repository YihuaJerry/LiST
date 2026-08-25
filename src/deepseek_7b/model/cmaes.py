from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch


@dataclass
class CMAESResult:
    best_point: np.ndarray
    best_score: float
    final_mean: np.ndarray
    final_sigma: float
    num_steps: int
    stopped_early: bool
    stop_reason: str
    history: List[Dict[str, object]]


class CMAES:
    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        popsize: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64).reshape(-1)
        self.dim = int(self.mean.size)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)

        self.popsize = int(popsize) if popsize else 4 + int(3 * np.log(max(self.dim, 2)))
        self.mu = self.popsize // 2
        raw_weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = raw_weights / np.sum(raw_weights)
        self.mu_eff = 1.0 / np.sum(self.weights ** 2)

        self.c_sigma = (self.mu_eff + 2.0) / (self.dim + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (self.dim + 1.0)) - 1.0) + self.c_sigma
        self.c_c = (4.0 + self.mu_eff / self.dim) / (self.dim + 4.0 + 2.0 * self.mu_eff / self.dim)
        self.c1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((self.dim + 2.0) ** 2 + self.mu_eff),
        )

        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.inv_sqrt_C = np.eye(self.dim, dtype=np.float64)
        self.chi_n = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim * self.dim))
        self.generation = 0

    def _update_eigensystem(self) -> None:
        self.C = (self.C + self.C.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(self.C)
        eigenvalues = np.maximum(eigenvalues, 1e-20)
        order = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        self.B = eigenvectors
        self.D = np.sqrt(eigenvalues)
        self.inv_sqrt_C = self.B @ np.diag(1.0 / self.D) @ self.B.T

    def ask(self) -> List[np.ndarray]:
        self._update_eigensystem()
        candidates: List[np.ndarray] = []
        self._last_zs: List[np.ndarray] = []
        self._last_ys: List[np.ndarray] = []
        for _ in range(self.popsize):
            z = self.rng.standard_normal(self.dim)
            y = self.B @ (self.D * z)
            x = self.mean + self.sigma * y
            candidates.append(x.astype(np.float64, copy=False))
            self._last_zs.append(z)
            self._last_ys.append(y)
        return candidates

    def tell(self, solutions: List[np.ndarray], scores: List[float]) -> None:
        if len(solutions) != self.popsize or len(scores) != self.popsize:
            raise ValueError("Population size mismatch in CMAES.tell().")

        order = np.argsort(np.asarray(scores, dtype=np.float64))
        ranked_ys = [self._last_ys[idx] for idx in order]

        old_mean = self.mean.copy()
        y_w = np.sum([w * y for w, y in zip(self.weights, ranked_ys[: self.mu])], axis=0)
        self.mean = old_mean + self.sigma * y_w

        inv_sqrt_y_w = self.inv_sqrt_C @ y_w
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * inv_sqrt_y_w

        norm_p_sigma = np.linalg.norm(self.p_sigma)
        expected_norm = math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2.0 * (self.generation + 1.0))) * self.chi_n
        h_sigma = float(norm_p_sigma / max(expected_norm, 1e-12) < (1.4 + 2.0 / (self.dim + 1.0)))

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w

        rank_mu = np.zeros_like(self.C)
        for weight, y in zip(self.weights, ranked_ys[: self.mu]):
            rank_mu += weight * np.outer(y, y)

        self.C = (
            (1.0 - self.c1 - self.c_mu + (1.0 - h_sigma) * self.c1 * self.c_c * (2.0 - self.c_c)) * self.C
            + self.c1 * np.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )

        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (norm_p_sigma / self.chi_n - 1.0))
        self.generation += 1


class TorchCMAES:
    def __init__(
        self,
        mean: Any,
        sigma: float,
        popsize: Optional[int] = None,
        seed: int = 42,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.mean = torch.as_tensor(mean, device=self.device, dtype=self.dtype).reshape(-1)
        self.dim = int(self.mean.numel())
        self.sigma = float(sigma)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

        self.popsize = int(popsize) if popsize else 4 + int(3 * np.log(max(self.dim, 2)))
        self.mu = self.popsize // 2
        mu_range = torch.arange(1, self.mu + 1, device=self.device, dtype=self.dtype)
        raw_weights = torch.log(mu_range.new_full((self.mu,), self.mu + 0.5)) - torch.log(mu_range)
        self.weights = raw_weights / raw_weights.sum()
        self.mu_eff = float((1.0 / torch.sum(self.weights ** 2)).item())

        self.c_sigma = (self.mu_eff + 2.0) / (self.dim + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (self.dim + 1.0)) - 1.0) + self.c_sigma
        self.c_c = (4.0 + self.mu_eff / self.dim) / (self.dim + 4.0 + 2.0 * self.mu_eff / self.dim)
        self.c1 = 2.0 / ((self.dim + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((self.dim + 2.0) ** 2 + self.mu_eff),
        )

        self.p_sigma = torch.zeros(self.dim, device=self.device, dtype=self.dtype)
        self.p_c = torch.zeros(self.dim, device=self.device, dtype=self.dtype)
        self.C = torch.eye(self.dim, device=self.device, dtype=self.dtype)
        self.B = torch.eye(self.dim, device=self.device, dtype=self.dtype)
        self.D = torch.ones(self.dim, device=self.device, dtype=self.dtype)
        self.inv_sqrt_C = torch.eye(self.dim, device=self.device, dtype=self.dtype)
        self.chi_n = math.sqrt(self.dim) * (1.0 - 1.0 / (4.0 * self.dim) + 1.0 / (21.0 * self.dim * self.dim))
        self.generation = 0

    def _update_eigensystem(self) -> None:
        self.C = (self.C + self.C.transpose(0, 1)) / 2.0
        eigenvalues, eigenvectors = torch.linalg.eigh(self.C)
        eigenvalues = torch.clamp(eigenvalues, min=1e-20)
        self.B = eigenvectors
        self.D = torch.sqrt(eigenvalues)
        self.inv_sqrt_C = self.B @ torch.diag(1.0 / self.D) @ self.B.transpose(0, 1)

    def ask(self) -> torch.Tensor:
        self._update_eigensystem()
        z = torch.randn(
            (self.popsize, self.dim),
            generator=self.generator,
            device=self.device,
            dtype=self.dtype,
        )
        y = (z * self.D.unsqueeze(0)) @ self.B.transpose(0, 1)
        x = self.mean.unsqueeze(0) + self.sigma * y
        self._last_zs = z
        self._last_ys = y
        return x

    def tell(self, solutions: torch.Tensor, scores: torch.Tensor) -> None:
        if int(solutions.size(0)) != self.popsize or int(scores.numel()) != self.popsize:
            raise ValueError("Population size mismatch in TorchCMAES.tell().")

        order = torch.argsort(scores.reshape(-1))
        ranked_ys = self._last_ys.index_select(0, order)

        old_mean = self.mean.clone()
        y_w = torch.sum(self.weights.unsqueeze(1) * ranked_ys[: self.mu], dim=0)
        self.mean = old_mean + self.sigma * y_w

        inv_sqrt_y_w = self.inv_sqrt_C @ y_w
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * inv_sqrt_y_w

        norm_p_sigma = float(torch.linalg.vector_norm(self.p_sigma).item())
        expected_norm = math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2.0 * (self.generation + 1.0))) * self.chi_n
        h_sigma = float(norm_p_sigma / max(expected_norm, 1e-12) < (1.4 + 2.0 / (self.dim + 1.0)))

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w

        rank_mu = (ranked_ys[: self.mu].transpose(0, 1) * self.weights) @ ranked_ys[: self.mu]
        self.C = (
            (1.0 - self.c1 - self.c_mu + (1.0 - h_sigma) * self.c1 * self.c_c * (2.0 - self.c_c)) * self.C
            + self.c1 * torch.outer(self.p_c, self.p_c)
            + self.c_mu * rank_mu
        )

        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (norm_p_sigma / self.chi_n - 1.0))
        self.generation += 1


def _record_numpy_history(
    history: List[Dict[str, object]],
    *,
    enabled: bool,
    step: int,
    mean: np.ndarray,
    sigma: float,
    scores: List[float],
    candidates: List[np.ndarray],
    step_best_score: float,
    best_score: float,
    improved: bool,
    no_improve_steps: int,
) -> None:
    if not enabled:
        return
    history.append(
        {
            "step": step,
            "mean": mean.astype(np.float64).tolist(),
            "sigma": float(sigma),
            "scores": [float(score) for score in scores],
            "candidates": [candidate.astype(np.float64).tolist() for candidate in candidates],
            "step_best_score": step_best_score,
            "global_best_score": float(best_score),
            "improved": bool(improved),
            "no_improve_steps": int(no_improve_steps),
        }
    )


def _record_torch_history(
    history: List[Dict[str, object]],
    *,
    enabled: bool,
    step: int,
    mean: torch.Tensor,
    sigma: float,
    scores: torch.Tensor,
    candidates: torch.Tensor,
    step_best_score: float,
    best_score: float,
    improved: bool,
    no_improve_steps: int,
) -> None:
    if not enabled:
        return
    history.append(
        {
            "step": step,
            "mean": mean.detach().cpu().to(torch.float64).tolist(),
            "sigma": float(sigma),
            "scores": scores.detach().cpu().to(torch.float64).tolist(),
            "candidates": candidates.detach().cpu().to(torch.float64).tolist(),
            "step_best_score": step_best_score,
            "global_best_score": float(best_score),
            "improved": bool(improved),
            "no_improve_steps": int(no_improve_steps),
        }
    )


def _optimize_cmaes_numpy(
    objective_fn: Callable[[Any], float],
    init_mean: Any,
    init_sigma: float,
    popsize: int,
    max_steps: int,
    seed: int,
    early_stop_patience: int,
    early_stop_min_delta: float,
    objective_batch_fn: Optional[Callable[[Any], Any]],
    record_history: bool,
) -> CMAESResult:
    optimizer = CMAES(mean=np.asarray(init_mean, dtype=np.float64), sigma=init_sigma, popsize=popsize, seed=seed)

    best_point = np.asarray(init_mean, dtype=np.float64).copy()
    best_score = float("inf")
    history: List[Dict[str, object]] = []
    no_improve_steps = 0
    executed_steps = 0
    stop_reason = "max_steps"

    for step in range(int(max_steps)):
        executed_steps = step + 1
        candidates = optimizer.ask()
        if objective_batch_fn is not None:
            raw_scores = objective_batch_fn(candidates)
            scores = [float(score) for score in raw_scores]
            if len(scores) != len(candidates):
                raise ValueError(
                    f"objective_batch_fn returned {len(scores)} scores for {len(candidates)} candidates."
                )
        else:
            scores = [float(objective_fn(candidate)) for candidate in candidates]

        step_best_idx = int(np.argmin(scores))
        step_best_score = float(scores[step_best_idx])
        improved = (not np.isfinite(best_score)) or (step_best_score < best_score - early_stop_min_delta)
        if improved:
            best_score = step_best_score
            best_point = np.asarray(candidates[step_best_idx], dtype=np.float64).copy()
            no_improve_steps = 0
        else:
            no_improve_steps += 1

        _record_numpy_history(
            history,
            enabled=record_history,
            step=step,
            mean=optimizer.mean,
            sigma=optimizer.sigma,
            scores=scores,
            candidates=candidates,
            step_best_score=step_best_score,
            best_score=best_score,
            improved=improved,
            no_improve_steps=no_improve_steps,
        )
        optimizer.tell(candidates, scores)
        if early_stop_patience > 0 and no_improve_steps >= early_stop_patience:
            stop_reason = "no_improvement"
            break

    return CMAESResult(
        best_point=best_point.astype(np.float64),
        best_score=float(best_score),
        final_mean=optimizer.mean.astype(np.float64),
        final_sigma=float(optimizer.sigma),
        num_steps=int(executed_steps),
        stopped_early=bool(stop_reason != "max_steps"),
        stop_reason=str(stop_reason),
        history=history,
    )


def _optimize_cmaes_torch(
    objective_fn: Callable[[Any], float],
    init_mean: Any,
    init_sigma: float,
    popsize: int,
    max_steps: int,
    seed: int,
    early_stop_patience: int,
    early_stop_min_delta: float,
    objective_batch_fn: Optional[Callable[[Any], Any]],
    record_history: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> CMAESResult:
    optimizer = TorchCMAES(
        mean=init_mean,
        sigma=init_sigma,
        popsize=popsize,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    best_point = torch.as_tensor(init_mean, device=device, dtype=dtype).reshape(-1).clone()
    best_score = float("inf")
    history: List[Dict[str, object]] = []
    no_improve_steps = 0
    executed_steps = 0
    stop_reason = "max_steps"

    for step in range(int(max_steps)):
        executed_steps = step + 1
        candidates = optimizer.ask()
        if objective_batch_fn is not None:
            raw_scores = objective_batch_fn(candidates)
            scores = torch.as_tensor(raw_scores, device=device, dtype=dtype).reshape(-1)
            if int(scores.numel()) != int(candidates.size(0)):
                raise ValueError(
                    f"objective_batch_fn returned {int(scores.numel())} scores for {int(candidates.size(0))} candidates."
                )
        else:
            scores = torch.tensor(
                [float(objective_fn(candidate)) for candidate in candidates],
                device=device,
                dtype=dtype,
            )

        step_best_idx = int(torch.argmin(scores).item())
        step_best_score = float(scores[step_best_idx].item())
        improved = (not np.isfinite(best_score)) or (step_best_score < best_score - early_stop_min_delta)
        if improved:
            best_score = step_best_score
            best_point = candidates[step_best_idx].detach().clone()
            no_improve_steps = 0
        else:
            no_improve_steps += 1

        _record_torch_history(
            history,
            enabled=record_history,
            step=step,
            mean=optimizer.mean,
            sigma=optimizer.sigma,
            scores=scores,
            candidates=candidates,
            step_best_score=step_best_score,
            best_score=best_score,
            improved=improved,
            no_improve_steps=no_improve_steps,
        )
        optimizer.tell(candidates, scores)
        if early_stop_patience > 0 and no_improve_steps >= early_stop_patience:
            stop_reason = "no_improvement"
            break

    return CMAESResult(
        best_point=best_point.detach().cpu().to(torch.float64).numpy(),
        best_score=float(best_score),
        final_mean=optimizer.mean.detach().cpu().to(torch.float64).numpy(),
        final_sigma=float(optimizer.sigma),
        num_steps=int(executed_steps),
        stopped_early=bool(stop_reason != "max_steps"),
        stop_reason=str(stop_reason),
        history=history,
    )


def optimize_cmaes(
    objective_fn: Callable[[Any], float],
    init_mean: Any,
    init_sigma: float,
    popsize: int,
    max_steps: int,
    seed: int = 42,
    early_stop_patience: int = 0,
    early_stop_min_delta: float = 0.0,
    objective_batch_fn: Optional[Callable[[Any], Any]] = None,
    backend: str = "auto",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    record_history: bool = True,
) -> CMAESResult:
    early_stop_patience = max(0, int(early_stop_patience))
    early_stop_min_delta = max(0.0, float(early_stop_min_delta))

    resolved_backend = str(backend).strip().lower()
    if resolved_backend == "auto":
        if device is not None and str(device).startswith("cuda"):
            resolved_backend = "torch"
        elif torch.is_tensor(init_mean) and init_mean.is_cuda:
            resolved_backend = "torch"
        else:
            resolved_backend = "numpy"

    if resolved_backend == "torch":
        resolved_device = device or (
            init_mean.device if torch.is_tensor(init_mean) else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        return _optimize_cmaes_torch(
            objective_fn=objective_fn,
            init_mean=init_mean,
            init_sigma=init_sigma,
            popsize=popsize,
            max_steps=max_steps,
            seed=seed,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            objective_batch_fn=objective_batch_fn,
            record_history=record_history,
            device=torch.device(resolved_device),
            dtype=dtype,
        )

    return _optimize_cmaes_numpy(
        objective_fn=objective_fn,
        init_mean=init_mean,
        init_sigma=init_sigma,
        popsize=popsize,
        max_steps=max_steps,
        seed=seed,
        early_stop_patience=early_stop_patience,
        early_stop_min_delta=early_stop_min_delta,
        objective_batch_fn=objective_batch_fn,
        record_history=record_history,
    )
