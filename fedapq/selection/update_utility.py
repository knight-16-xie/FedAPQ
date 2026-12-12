"""Server-side utility measurements derived from already uploaded models."""

from __future__ import annotations

import math

import torch


def model_update_l2_norm(reference_model: torch.nn.Module, updated_model: torch.nn.Module) -> float:
    """Return ||updated-reference||_2 over trainable parameters.

    Both models already exist at the server after local training, so this adds
    neither client computation nor communication.  Buffers such as BatchNorm
    running statistics are deliberately excluded: the candidate is an update
    norm over optimized parameters, not a whole-state distance.
    """

    reference = dict(reference_model.named_parameters())
    updated = dict(updated_model.named_parameters())
    if reference.keys() != updated.keys():
        missing = sorted(set(reference) ^ set(updated))
        raise ValueError(f"Model parameter mismatch: {missing}")

    squared_norm = 0.0
    with torch.no_grad():
        for name, updated_parameter in updated.items():
            reference_parameter = reference[name]
            # Clients are moved back to CPU after training in this codebase.
            # Compute in float64 on CPU for a stable scalar diagnostic.
            delta = (
                updated_parameter.detach().to(device="cpu", dtype=torch.float64)
                - reference_parameter.detach().to(device="cpu", dtype=torch.float64)
            )
            squared_norm += float(torch.sum(delta * delta).item())
    result = math.sqrt(max(squared_norm, 0.0))
    return float(result)
