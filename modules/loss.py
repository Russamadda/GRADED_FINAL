import torch
import torch.nn as nn

class PHOSCLoss(nn.Module):
    """
    PHOS: regression (MSE)     -> y['phos'] vs targets[:,:phos_dim]
    PHOC: multi-label cls (BCE)-> y['phoc'] vs targets[:,phos_dim:phos_dim+phoc_dim]
    Final loss = phos_w * MSE + phoc_w * BCE
    """
    def __init__(self, phos_w: float = 3, phoc_w: float = 1.0):
        super().__init__()
        self.phos_w = phos_w
        self.phoc_w = phoc_w
        self.mse = nn.MSELoss(reduction="mean")
        self.bce = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(self, y: dict, targets: torch.Tensor) -> torch.Tensor:
        # predictions
        pred_phos: torch.Tensor = y["phos"]   # [B, phos_dim]
        pred_phoc: torch.Tensor = y["phoc"]   # [B, phoc_dim]

        # split targets by using the model's output dims (robust, no hardcoding)
        phos_dim = pred_phos.shape[1]
        phoc_dim = pred_phoc.shape[1]

        t_phos = targets[:, :phos_dim]
        t_phoc = targets[:, phos_dim:phos_dim + phoc_dim]

        # ensure dtype/device match
        t_phos = t_phos.to(pred_phos.device, dtype=pred_phos.dtype)
        t_phoc = t_phoc.to(pred_phoc.device, dtype=pred_phoc.dtype)

        # compute losses (keep them as tensors — do NOT .item())
        loss_phos = self.mse(pred_phos, t_phos)
        loss_phoc = self.bce(pred_phoc, t_phoc)

        return self.phos_w * loss_phos + self.phoc_w * loss_phoc
