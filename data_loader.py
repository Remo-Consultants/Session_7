import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

# CIFAR-10 dataset statistics
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

class CIFAR10Dataset(torchvision.datasets.CIFAR10):
    def __init__(self, root="./data", train=True, download=True, transform=None):
        super().__init__(root=root, train=train, download=download, transform=transform)

    def __getitem__(self, index):
        img, label = self.data[index], self.targets[index]
        if self.transform is not None:
            augmented = self.transform(image=img)
            img = augmented["image"]
        return img, label

def get_train_dataloader(batch_size=64, num_workers=4):
    train_transforms = A.Compose([
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        A.HorizontalFlip(p=0.5),
        A.Affine(
            scale=(0.9, 1.1), # Corresponds to scale_limit=0.1
            translate_percent=0.1, # Corresponds to shift_limit=0.1
            rotate=(-15, 15), # Corresponds to rotate_limit=15
            border_mode=0, # Changed from cval to border_mode
            p=0.5
        ),
        A.CoarseDropout( # Reverted to CoarseDropout
            p=0.5,
            max_holes=1,
            max_height=16,
            max_width=16,
            fill_value=CIFAR10_MEAN, # Using the normalized mean for fill_value
        ),
        ToTensorV2(),
    ])
    train_dataset = CIFAR10Dataset(train=True, transform=train_transforms)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    return train_loader

def get_test_dataloader(batch_size=64, num_workers=4):
    test_transforms = A.Compose([
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ToTensorV2(),
    ])
    test_dataset = CIFAR10Dataset(train=False, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return test_loader

if __name__ == '__main__':
    # Example usage:
    train_loader = get_train_dataloader(batch_size=64)
    test_loader = get_test_dataloader(batch_size=64)

    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of testing batches: {len(test_loader)}")

    for images, labels in train_loader:
        print(f"Train Image batch shape: {images.shape}")
        print(f"Train Label batch shape: {labels.shape}")
        break

    for images, labels in test_loader:
        print(f"Test Image batch shape: {images.shape}")
        print(f"Test Label batch shape: {labels.shape}")
        break