"""
MNIST Dataset Loading Example for Deep Learning Projects
=====================================================

This script demonstrates how to load and preprocess the MNIST dataset using PyTorch.
MNIST is a database of handwritten digits (0-9) commonly used for training various
image processing and machine learning systems.

Key Features of MNIST:
- Training Set: 60,000 examples
- Test Set: 10,000 examples
- Image Size: 28x28 pixels (grayscale)
- Labels: Digits from 0 to 9

Example Usage in Your Project:
-----------------------------
from read_MNIST import load_data

# Get train and test dataloaders
train_loader, test_loader = load_data()

# Iterate through batches
for images, labels in train_loader:
    # images shape: [batch_size, 1, 28, 28]
    # labels shape: [batch_size]

    # Your training code here
    # Example:
    # forward propagation based on input images to get outputs
    # calculate loss between outputs and labels by loss function you designed
    # backward propagation based on both backward function you designed and calculated loss

"""

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


def dataloader(train_dataset, test_dataset, batch_size=128):
    """
    Creates DataLoader objects for both training and testing datasets.

    Parameters:
    -----------
    train_dataset : torch.utils.data.Dataset
        The training dataset for training model
    test_dataset : torch.utils.data.Dataset
        The testing dataset for testing model
    batch_size : int, optional (default=128)
        Number of samples per batch

    Returns:
    --------
    tuple(DataLoader, DataLoader)
        Train and test dataloaders
    """
    train_loader = DataLoader(dataset=train_dataset,
                              batch_size=batch_size,
                              shuffle=True)
    test_loader  = DataLoader(dataset=test_dataset,
                              batch_size=batch_size,
                              shuffle=False)
    return train_loader, test_loader


def load_data():
    """
    Loads and preprocesses the MNIST dataset.

    Preprocessing:
    1. Convert images to PyTorch tensors
    2. Normalise pixel values to [-1, 1]
       (ToTensor → [0,1]; Normalize((0.5,),(0.5,)) → [-1,1])

    Returns:
    --------
    tuple(DataLoader, DataLoader)
        Train and test dataloaders
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root="./data/mnist", train=True,  download=True, transform=transform)
    test_dataset  = torchvision.datasets.MNIST(
        root="./data/mnist", train=False, download=True, transform=transform)

    print("The number of training data:", len(train_dataset))
    print("The number of testing data:",  len(test_dataset))

    return dataloader(train_dataset, test_dataset)
