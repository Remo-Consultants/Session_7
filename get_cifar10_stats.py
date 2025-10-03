import torch
import torchvision
import torchvision.transforms as transforms

transform = transforms.Compose(
    [transforms.ToTensor()]
)

trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=len(trainset),
                                          shuffle=False, num_workers=2)

data = next(iter(trainloader))
mean = data[0].mean(axis=(0,2,3))
std = data[0].std(axis=(0,2,3))

print(f"Mean: {mean}")
print(f"Std: {std}")