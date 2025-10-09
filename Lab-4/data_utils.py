import os
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets, utils 
import torch
import torch.nn.functional as F

# ----------------------------
# DATASET
# ----------------------------
class PokemonDataset(Dataset):
    def __init__(self, root, transform=None):
        self.data = []
        for f in os.listdir(root):
            if f.endswith(".png") or f.endswith(".jpg"):
                self.data.append(os.path.join(root, f))
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = Image.open(self.data[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img


class PokemonDatasetConditional(Dataset):
    
    def __init__(self, root, root_label, transform=None):
        self.data = []
        for f in os.listdir(root):
            if f.endswith(".png") or f.endswith(".jpg"):
                self.data.append(os.path.join(root, f))
        self.transform = transform
