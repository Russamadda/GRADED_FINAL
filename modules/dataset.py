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
        # Inputs from main.py; 'augment' is only set True for training
        self.root_dir = os.path.expanduser(root_dir)
        self.transform = transform
        self.use_augment = augment

        # Light OCR-friendly data augmentation (applied on the tensors)
        self.augment = T.RandomApply([
            T.RandomAffine(degrees=3, translate=(0.02, 0.05), scale=(0.95, 1.05), shear=2),
            T.RandomPerspective(distortion_scale=0.15, p=0.5),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ], p=0.35)

        # Normalize to ~[-1, 1] after ToTensor
        self.normalize = T.Normalize(mean=[0.5, 0.5, 0.5],
                                     std=[0.5, 0.5, 0.5])

        # CSV > DataFrame, robust to header naming
        csvfile = os.path.expanduser(csvfile)
        df = pd.read_csv(csvfile)
        lower = {c.lower(): c for c in df.columns}
        img_col  = lower.get("image") or lower.get("filename") or lower.get("file")
        word_col = lower.get("word")  or lower.get("label")    or lower.get("text")
        if img_col is None or word_col is None:
            raise ValueError(f"CSV must contain image and word columns. Found: {list(df.columns)}")
        df = df.rename(columns={img_col: "Image", word_col: "Word"}).copy()

        # Build PHOC/PHOS/PHOSC targets
        phoc_list, phos_list, phosc_list = [], [], []
        for w in df["Word"].astype(str):
            phoc = np.asarray(generate_phoc_vector(w), dtype=np.float32)   # classification target
            phos = np.asarray(generate_phos_vector(w), dtype=np.float32)   # regression target
            phosc = np.concatenate([phos, phoc], axis=0)                   # combined vector
            phoc_list.append(phoc); phos_list.append(phos); phosc_list.append(phosc)

        df["phoc"] = phoc_list
        df["phos"] = phos_list
        df["phosc"] = phosc_list
        self.df_all = df[["Image", "Word", "phos", "phoc", "phosc"]].reset_index(drop=True)

    def __getitem__(self, index):
        # Load image
        img_rel = self.df_all.iloc[index, 0]
        img_path = os.path.join(self.root_dir, img_rel)
        image = io.imread(img_path)

        # Guarantee 3 channels: gray→RGB, RGBA→RGB
        if image.ndim == 2:
            image = np.stack([image, image, image], axis=-1)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = image[:, :, :3]

        # Target: PHOSC = [PHOS | PHOC]
        target_np = self.df_all.iloc[index, len(self.df_all.columns) - 1]
        y = torch.from_numpy(target_np).to(dtype=torch.float32)

        # To tensor (CxHxW)
        if self.transform:
            image = self.transform(image)   # pass transforms.ToTensor() from main.py
        else:
            t = torch.from_numpy(image).float().permute(2, 0, 1)
            image = t / 255.0 if t.max() > 1 else t

        # Just in case: expand grayscale tensors to 3 channels
        if image.shape[0] == 1:
            image = image.repeat(3, 1, 1)

        # Augment only when requested (for training)
        if self.use_augment:
            image = self.augment(image)

        # Normalize last
        image = self.normalize(image)

        # Return image, target, and raw word
        return image.float(), y.float(), self.df_all.iloc[index, 1]

    def __len__(self):
        return len(self.df_all)
