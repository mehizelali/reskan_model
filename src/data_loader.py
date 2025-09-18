import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from timm.data.auto_augment import rand_augment_transform
from typing import Tuple, Optional, Dict

def get_data_loaders(
    dataset_name: str = 'cifar10',
    batch_size: int = 128,
    num_workers: int = 4,
    img_size: int = 224,
    aug_type: str = 'deit'
) -> Tuple[DataLoader, DataLoader, int, float]:
    """
    Returns train and test dataloaders with DeiT-style augmentations for CIFAR-10/100 and SVHN.
    
    Args:
        dataset_name: 'cifar10', 'cifar100', or 'svhn'
        batch_size: Batch size per GPU
        num_workers: Workers for data loading
        img_size: Target image size (resized and center-cropped)
        aug_type: 'basic' (simple augs) or 'deit' (RandAugment + ColorJitter + RandomErasing)
    
    Returns:
        trainloader, testloader, num_classes, label_smoothing
    """
    # Dataset-specific normalization stats
    NORMALIZATION_STATS = {
        'cifar10': {'mean': [0.4914, 0.4822, 0.4465], 'std': [0.2023, 0.1994, 0.2010]},
        'cifar100': {'mean': [0.5071, 0.4865, 0.4409], 'std': [0.2673, 0.2564, 0.2762]},
        'svhn': {'mean': [0.4377, 0.4438, 0.4728], 'std': [0.1980, 0.2010, 0.1970]},
    }
    
    # Dataset configuration
    DATASET_CONFIG = {
        'cifar10': {
            'train': torchvision.datasets.CIFAR10,
            'test': torchvision.datasets.CIFAR10,
            'num_classes': 10,
            'root': './data/cifar10',
            'train_kwargs': {'train': True, 'download': True},
            'test_kwargs': {'train': False, 'download': True}
        },
        'cifar100': {
            'train': torchvision.datasets.CIFAR100,
            'test': torchvision.datasets.CIFAR100,
            'num_classes': 100,
            'root': './data/cifar100',
            'train_kwargs': {'train': True, 'download': True},
            'test_kwargs': {'train': False, 'download': True}
        },
        'svhn': {
            'train': torchvision.datasets.SVHN,
            'test': torchvision.datasets.SVHN,
            'num_classes': 10,
            'root': './data/svhn',
            'train_kwargs': {'split': 'train', 'download': True},
            'test_kwargs': {'split': 'test', 'download': True}
        }
    }
    
    cfg = DATASET_CONFIG[dataset_name]
    norm_stats = NORMALIZATION_STATS[dataset_name]
    
    # DeiT-style augmentations
    if aug_type == 'deit':
        transform_train = transforms.Compose([
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(img_size, padding=4, padding_mode='reflect'),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            rand_augment_transform('rand-m9-mstd0.5-inc1', {}),
            transforms.ToTensor(),
            transforms.Normalize(norm_stats['mean'], norm_stats['std']),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ])
    else:  # Basic augmentations
        transform_train = transforms.Compose([
            transforms.Resize(img_size),
            transforms.RandomCrop(img_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(norm_stats['mean'], norm_stats['std']),
        ])
    
    transform_test = transforms.Compose([
        transforms.Resize(int(img_size / 0.875), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(norm_stats['mean'], norm_stats['std']),
    ])
    
    # Load datasets
    trainset = cfg['train'](root=cfg['root'], transform=transform_train, **cfg['train_kwargs'])
    testset = cfg['test'](root=cfg['root'], transform=transform_test, **cfg['test_kwargs'])
    
    # Create dataloaders
    trainloader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,persistent_workers = True
    )
    testloader = DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,persistent_workers = True
    )
    
    return trainloader, testloader, cfg['num_classes']
