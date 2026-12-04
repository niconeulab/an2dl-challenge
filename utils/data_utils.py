
import os
import cv2
import numpy as np

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
EXT = ".png"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# Apply CLAHE to improve local contrast
class RandomCLAHE:
    def __init__(self, p=0.3, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.p = p
        self.clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid_size
        )

    def __call__(self, img):
        if np.random.random() > self.p:
            return img

        img = np.array(img.convert("RGB"))

        # Convert RGB to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE only to the luminance channel
        l = self.clahe.apply(l)

        lab = cv2.merge((l, a, b))
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        return Image.fromarray(img)



def get_transforms(train):

    if train:
        return transforms.Compose([

            # Slight random crop, preserving galaxy structures
            transforms.RandomResizedCrop(
                IMG_SIZE,
                scale=(0.95, 1.0),
                ratio=(0.95, 1.05)
            ),

            # Geometric augmentations
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),

            # Mild brightness, contrast and saturation variations
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.05,
                        contrast=0.10,
                        saturation=0.02
                    )
                ],
                p=0.2
            ),

            # Tensor conversion
            transforms.ToTensor(),

            # ImageNet normalization
            transforms.Normalize(MEAN, STD)
        ])

    else:
        return transforms.Compose([
            transforms.Resize(IMG_SIZE),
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
