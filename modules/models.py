import torch
import torch.nn as nn
from modules.pyramidpooling import TemporalPyramidPooling
from timm.models.registry import register_model  

from utils import generate_phoc_vector, generate_phos_vector

# Infer target dims from utils 
_PHOC_DIM = len(generate_phoc_vector("a"))
_PHOS_DIM = len(generate_phos_vector("a"))

class PHOSCnet(nn.Module):
    def __init__(self):
        super().__init__()

        # VGG-style conv stack (13 conv layers) matching the TF reference
        self.conv = nn.Sequential(
            # 50x250 > 25x125
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 25x125 > 12x62
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 12x62 > 6x31
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # keep 6x31
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
        )

        
        self.temporal_pool = TemporalPyramidPooling([1, 2, 5])  
        feat_dim = 512 * 8

        # PHOS (regression) and PHOC (multi-label classification)
        self.phos = nn.Sequential(
            nn.Linear(feat_dim, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(4096, _PHOS_DIM)
        )
        self.phoc = nn.Sequential(
            nn.Linear(feat_dim, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(4096, _PHOC_DIM)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.temporal_pool(x)         
        return {"phos": self.phos(x), "phoc": self.phoc(x)}

@register_model
def PHOSCnet_temporalpooling(**kwargs):
    return PHOSCnet()
