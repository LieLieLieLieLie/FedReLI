from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class ResidualMap(nn.Module):
    def __init__(self, slots: int, hidden: int, rank: int):
        super().__init__()
        self.down = nn.Linear(slots, rank, bias=False)
        self.up = nn.Linear(rank, hidden, bias=False)
        nn.init.orthogonal_(self.down.weight)
        nn.init.zeros_(self.up.weight)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(c)))


class StencilAdapter(nn.Module):
    """Frozen-feature adapter with global stable and private nuisance paths."""

    def __init__(self, input_dim: int, num_classes: int, hidden: int = 128,
                 slots: int = 64, rank: int = 16):
        super().__init__()
        self.input_dim, self.num_classes = input_dim, num_classes
        self.hidden, self.slots, self.rank = hidden, slots, rank
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
        )
        self.dictionary = nn.Linear(hidden, slots, bias=False)
        nn.init.orthogonal_(self.dictionary.weight)
        self.global_adapter = ResidualMap(slots, hidden, rank)
        self.private_adapter = ResidualMap(slots, hidden, rank)
        self.private_gate = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid())
        self.classifier = nn.Linear(hidden, num_classes)
        self.supervisor = nn.Linear(hidden, num_classes)
        self.register_buffer("stability", torch.ones(slots))
        # These scalars are experimental-protocol parameters rather than
        # learned client state.  Keeping them as plain attributes makes their
        # use explicit without adding method-only communication.
        self.factual_adapter_scale = 1.0
        self.synthesis_weight = 0.0  # bypass weight lambda_h = 1.0 - synthesis_weight (default 1.0)
        self.stability_floor = 0.25
        self.normalize_gate = True

    @torch.no_grad()
    def project_dictionary_stiefel(self) -> float:
        """Exact polar retraction onto the Stiefel manifold D D^T = I_K."""
        w = self.dictionary.weight.data
        u, _, vh = torch.linalg.svd(w.float(), full_matrices=False)
        w.copy_((u @ vh).to(w.dtype))
        eye = torch.eye(w.shape[0], device=w.device, dtype=torch.float32)
        return float(torch.linalg.norm(w.float() @ w.float().T - eye, ord="fro").item())

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        w = self.dictionary.weight.data.float()
        eye = torch.eye(w.shape[0], device=w.device, dtype=torch.float32)
        return float(torch.linalg.norm(w @ w.T - eye, ord="fro").item())

    @property
    def private_prefixes(self):
        return ("private_adapter", "private_gate", "supervisor")

    def set_stability(self, stability: torch.Tensor) -> None:
        self.stability.copy_(stability.detach().to(self.stability))

    def forward(self, x: torch.Tensor, personalized: bool = True,
                counterfactual: Optional[torch.Tensor] = None,
                critic_shared_grad: bool = False,
                stencil_path: bool = False,
                critic_mode: str = "residual",
                bypass_mode: str = "orthogonal") -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.projector(x)
        c = self.dictionary(h)
        stable = self.stability.clamp(0.02, 0.98)
        mixed_code = c
        if counterfactual is not None:
            mixed_code = c * stable + counterfactual * (1.0 - stable)
        raw_gate = self.stability_floor + (1.0 - self.stability_floor) * stable
        # Unit-mean-gain stencil normalization (analogous to inverted dropout):
        # enforces mean(g_t) = 1 so coordinates with m_{tk} > mean(m_t) receive
        # relative gain g_{tk} > 1 while those with m_{tk} < mean(m_t) are
        # relatively attenuated, avoiding systematic mean-gain shrinkage.
        norm_gate = raw_gate / raw_gate.mean().clamp_min(1e-4) if self.normalize_gate else raw_gate
        stable_code = mixed_code * norm_gate
        nuisance_code = c * (1.0 - stable)
        global_residual = self.global_adapter(stable_code)
        analysis_reconstruction = F.linear(c, self.dictionary.weight.T)
        stable_reconstruction = F.linear(stable_code, self.dictionary.weight.T)
        h_perp = h - analysis_reconstruction
        private_residual = self.private_adapter(nuisance_code)
        gate = self.private_gate(h) if personalized else torch.zeros((len(h), 1), device=h.device)
        if stencil_path:
            # Exact orthogonal subspace decomposition under D D^T = I_K:
            # h = h_perp + D^T c, with D h_perp = 0.
            # lambda_h = 1.0 - synthesis_weight explicitly weights h_perp in
            # BOTH factual deployment and counterfactual training.
            lambda_h = 1.0 - self.synthesis_weight
            if bypass_mode == "bypass_only":
                representation = h_perp
            elif bypass_mode == "dict_only":
                representation = stable_reconstruction + self.factual_adapter_scale * global_residual
            else:
                representation = (
                    lambda_h * h_perp
                    + stable_reconstruction
                    + self.factual_adapter_scale * global_residual
                    + gate * private_residual
                )
        else:
            representation = h + global_residual + gate * private_residual
        logits = self.classifier(representation)
        # Residual-only quarantined nuisance critic (default): measures pure
        # local shortcut predictability inside rejected coordinates c^n.
        critic_base = h if critic_shared_grad else h.detach()
        critic_code = nuisance_code if critic_shared_grad else nuisance_code.detach()
        critic_residual = self.private_adapter(critic_code)
        if critic_mode == "h_only":
            critic_input = critic_base
        elif critic_mode == "joint":
            critic_input = critic_base + critic_residual
        else:
            critic_input = critic_residual
        return logits, {
            "base": h,
            "h_perp": h_perp,
            "code": c,
            "stable_code": stable_code,
            "nuisance_code": nuisance_code,
            "global_residual": global_residual,
            "analysis_reconstruction": analysis_reconstruction,
            "stable_reconstruction": stable_reconstruction,
            "private_residual": private_residual,
            "gate": gate,
            "supervisor_logits": self.supervisor(critic_input),
        }

    def shared_state(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith(self.private_prefixes)}

    def communication_parameters(self, method: str) -> int:
        if method in {"DiPrompT", "FedOTP", "gPerXAN", "FedDSPG", "FedSTENCIL"}:
            return sum(v.numel() for k, v in self.state_dict().items()
                       if not k.startswith(self.private_prefixes) and k != "stability")
        return sum(p.numel() for p in self.parameters())
