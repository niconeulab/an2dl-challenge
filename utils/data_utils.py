
import os
import numpy as np

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 320
EXT = ".png"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]



def get_transforms(train):
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05)
            ),

            # Gaussian Blur: leggero, applicato nel 15% dei casi
            transforms.RandomApply([
                transforms.GaussianBlur(
                    kernel_size=3,
                    sigma=(0.1, 0.8)
                )
            ], p=0.15),

            # Sharpening: manteniamo la configurazione precedente
            transforms.RandomApply([
                transforms.RandomAdjustSharpness(
                    sharpness_factor=1.5
                )
            ], p=0.15),

            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD)
        ])


class GalaxyDataset(Dataset):
    def __init__(self, df, img_dir, train=False):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.has_labels = "label" in self.df.columns
        self.transform = get_transforms(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img_id = self.df.loc[i, "id"]

        img = Image.open(
            os.path.join(self.img_dir, img_id + EXT)
        ).convert("RGB")

        img = self.transform(img)

        if self.has_labels:
            return img, int(self.df.loc[i, "label"])

        return img, img_id
