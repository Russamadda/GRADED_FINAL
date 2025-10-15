import torch
import torch.nn as nn
from modules.pyramidpooling import TemporalPyramidPooling
from timm.models import register_model

from utils import generate_phoc_vector, generate_phos_vector

_PHOC_DIM = len(generate_phoc_vector("a"))
_PHOS_DIM = len(generate_phos_vector("a"))

def CBR(in_ch,out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )

class PHOSCnet(nn.Module):
    def __init__(self):
        super().__init__()
        # Inndata: (B,3,50,250)
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64,64,3,padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                         # -> 25x125

            nn.Conv2d(64,128,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128,128,3,padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                         # -> 12x62

            nn.Conv2d(128,256,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256,256,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256,256,3,padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                         # -> 6x31

            nn.Conv2d(256,512,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512,512,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512,512,3,padding=1), nn.ReLU(inplace=True),
            # ikke global pool – vi bruker TPP
        )

        # Temporal pyramid pooling med nivåer [1, 2, 5]
        self.temporal_pool = TemporalPyramidPooling([1, 2, 5])  # sum=8

        # Etter TPP: 512 kanaler * 8 bins = 4096 features
        feat_dim = 512 * 8

        self.phos = nn.Sequential(
            nn.Linear(feat_dim, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(4096, _PHOS_DIM)
        )
        self.phoc = nn.Sequential(
            nn.Linear(feat_dim, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(4096, _PHOC_DIM)  # logits (BCEWithLogitsLoss)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.temporal_pool(x)          # (B, 4096)
        return {"phos": self.phos(x), "phoc": self.phoc(x)}

@register_model
def PHOSCnet_temporalpooling(**kwargs):
    return PHOSCnet()
