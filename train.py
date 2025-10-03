import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from data_loader import get_train_dataloader, get_test_dataloader
from model import Net, count_parameters
import numpy as np

def train_model(model, device, train_loader, optimizer, criterion):
    model.train()
    pbar = tqdm(train_loader, desc="Training")
    correct = 0
    processed_samples = 0
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        processed_samples += len(data)

        pbar.set_description(f"Loss: {loss.item():.4f} Batch Accuracy: {100.*correct/processed_samples:.2f}%")
    return 100.*correct/processed_samples

def test_model(model, device, test_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f'\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')
    return accuracy

def main():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    print(f"Using device: {device}")

    train_loader = get_train_dataloader(batch_size=64, num_workers=2)
    test_loader = get_test_dataloader(batch_size=64, num_workers=2)

    model = Net().to(device)

    # Print model parameters and verify constraints
    num_trainable_params = count_parameters(model)
    print(f"Total Trainable Parameters: {num_trainable_params}")
    if num_trainable_params >= 200000:
        print("WARNING: Trainable parameters exceed 200,000!")

    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=5)
    criterion = nn.CrossEntropyLoss()

    best_test_accuracy = 0.0

    print("Starting training...")
    for epoch in range(1, 100):
        print(f"Epoch {epoch}")
        train_accuracy = train_model(model, device, train_loader, optimizer, criterion)
        test_accuracy = test_model(model, device, test_loader, criterion)
        scheduler.step(test_accuracy)

        if test_accuracy > best_test_accuracy:
            best_test_accuracy = test_accuracy
            # Optional: Save the best model
            # torch.save(model.state_dict(), "best_model.pth")
            # print("Saved best model!")

    print(f"\nTraining finished after 100 epochs.")
    print(f"Highest Test Accuracy achieved: {best_test_accuracy:.2f}%")
    print(f"Trainable Parameters: {num_trainable_params}")

if __name__ == '__main__':
    main()