import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from skimage import io

from utils import generate_phoc_vector, generate_phos_vector

import torchvision.transforms as T

class phosc_dataset(Dataset):
    def __init__(self, csvfile, root_dir, transform=None, calc_phosc=True, augment=False):
        self.root_dir = os.path.expanduser(root_dir)
        self.transform = transform  # forventes ToTensor() fra main
        self.use_augment = augment
        # Lett augmentering som funker på tensorer (kjøres etter ToTensor)
        self.augment = T.RandomApply([
            T.RandomAffine(degrees=3, translate=(0.02, 0.05), scale=(0.95, 1.05), shear=2),
            T.RandomPerspective(distortion_scale=0.15, p=0.5),
            T.ColorJitter(brightness=0.1, contrast=0.1)
        ], p=0.35)

        # Normalisering til cirka [-1,1]
        self.normalize = T.Normalize(mean=[0.5, 0.5, 0.5],
                                     std=[0.5, 0.5, 0.5])

        # --- CSV
        csvfile = os.path.expanduser(csvfile)
        df = pd.read_csv(csvfile)

        # --- kolonner
        lower = {c.lower(): c for c in df.columns}
        img_col  = lower.get("image") or lower.get("filename") or lower.get("file")
        word_col = lower.get("word")  or lower.get("label")    or lower.get("text")
        if img_col is None or word_col is None:
            raise ValueError(f"CSV må ha bildefil og ord-kolonner. Fant: {list(df.columns)}")

        df = df.rename(columns={img_col: "Image", word_col: "Word"}).copy()

        # --- PHOC/PHOS/PHOSC
        phoc_list, phos_list, phosc_list = [], [], []
        for w in df["Word"].astype(str):
            phoc = np.asarray(generate_phoc_vector(w), dtype=np.float32)
            phos = np.asarray(generate_phos_vector(w), dtype=np.float32)
            phosc = np.concatenate([phos, phoc], axis=0)
            phoc_list.append(phoc)
            phos_list.append(phos)
            phosc_list.append(phosc)

        df["phoc"] = phoc_list
        df["phos"] = phos_list
        df["phosc"] = phosc_list

        self.df_all = df[["Image", "Word", "phos", "phoc", "phosc"]].reset_index(drop=True)

    def __getitem__(self, index):
        img_path = os.path.join(self.root_dir, self.df_all.iloc[index, 0])
        image = io.imread(img_path)  # HxW eller HxWxC

        y = torch.tensor(self.df_all.iloc[index, len(self.df_all.columns) - 1])

        if self.transform:
            image = self.transform(image)   # ToTensor()
        else:
            # fallback
            t = torch.from_numpy(image).float()
            if t.ndim == 2:
                t = t.unsqueeze(0)
            elif t.ndim == 3:
                t = t.permute(2, 0, 1)
            image = t / 255.0 if t.max() > 1 else t

        # sikre 3 kanaler (noen IAM bilder kan være gråskala)
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)

        if self.use_augment:
            image = self.augment(image)

        # AUG (kun lett, fungerer både i train/val; du kan skru av ved å sette p=0 over)
        image = self.augment(image)

        # Normalisering [-1,1]
        image = self.normalize(image)

        return image.float(), y.float(), self.df_all.iloc[index, 1]

    def __len__(self):
        return len(self.df_all)
