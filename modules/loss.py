import torch
import torch.nn as nn

class PHOSCLoss(nn.Module):
  
    def __init__(self, phos_w: float = 3.0, phoc_w: float = 1.0):
        super().__init__()
        self.phos_w = phos_w      # weight for PHOS regression
        self.phoc_w = phoc_w      # weight for PHOC classification
        self.mse = nn.MSELoss(reduction="mean")
        self.bce = nn.BCEWithLogitsLoss(reduction="mean")  # matches logits from the PHOC head

    def forward(self, y: dict, targets: torch.Tensor) -> torch.Tensor:
        # Model outputs (dict) > split heads
        pred_phos: torch.Tensor = y["phos"]   # shape [B, phos_dim]
        pred_phoc: torch.Tensor = y["phoc"]   # shape [B, phoc_dim]

        # Splits the target vector using the model output sizes, avoids hardcoding
        phos_dim = pred_phos.shape[1]
        phoc_dim = pred_phoc.shape[1]
        t_phos = targets[:, :phos_dim]
        t_phoc = targets[:, phos_dim:phos_dim + phoc_dim]

        # Ensure dtype/device match
        t_phos = t_phos.to(pred_phos.device, dtype=pred_phos.dtype)
        t_phoc = t_phoc.to(pred_phoc.device, dtype=pred_phoc.dtype)

        # Compute per-head losses (keep as tensors for weighted sum)
        loss_phos = self.mse(pred_phos, t_phos)
        loss_phoc = self.bce(pred_phoc, t_phoc)

        # Weighted sum
        return self.phos_w * loss_phos + self.phoc_w * loss_phoc
