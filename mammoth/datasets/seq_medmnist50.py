import os
from typing import Tuple
import numpy as np

import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder

from datasets.transforms.denormalization import DeNormalize
from datasets.utils.continual_dataset import ContinualDataset, store_masked_loaders
from datasets.utils import set_default_from_args

class MyMEDMNIST50(ImageFolder):
    def __init__(self, root, transform=None) -> None:
        super().__init__(root=root, transform=transform)

        new_samples = []
        new_targets = []

        for path, _ in self.samples:
            folder_name = os.path.basename(os.path.dirname(path))
            try:
                class_idx = int(folder_name.split('_')[-1])
            except ValueError:
                class_idx = self.class_to_idx[folder_name]

            new_samples.append((path, class_idx))
            new_targets.append(class_idx)

        self.samples = new_samples
        self.targets = np.array(new_targets, dtype=int)
        self.data = np.array([s[0] for s in self.samples])
        self.not_aug_transform = transforms.ToTensor()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        path = self.data[index]
        target = int(self.targets[index])

        img = self.loader(path)
        not_aug_img = self.not_aug_transform(img)

        if self.transform is not None:
            img = self.transform(img)

        return img, target, not_aug_img

class TestMEDMNIST50(MyMEDMNIST50):
    def __init__(self, root, transform=None) -> None:
        super().__init__(root=root, transform=transform)

class SequentialMEDMNIST50(ContinualDataset):
    NAME = "seq-medmnist50"
    SETTING = "class-il"
    N_CLASSES_PER_TASK = 5
    N_TASKS = 10
    N_CLASSES = 50
    SIZE = (224, 224)
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)
    
    TRANSFORM = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    def get_data_loaders(self) -> Tuple:
        transform = self.TRANSFORM
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            self.get_normalization_transform(),
        ])

        root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "data", "MEDMNIST50_500_100")
        )

        train_dataset = MyMEDMNIST50(root=os.path.join(root, "train"), transform=transform)
        test_dataset = TestMEDMNIST50(root=os.path.join(root, "test"), transform=test_transform)

        
        train, test = store_masked_loaders(train_dataset, test_dataset, self)
        print("AFTER MASK:")
        print("len(train_dataset.samples):", len(train_dataset.samples))
        print("len(train_dataset.data):", len(train_dataset.data))
        print("len(train_dataset.targets):", len(train_dataset.targets))
        print("len(test_dataset.samples):", len(test_dataset.samples))
        print("len(test_dataset.data):", len(test_dataset.data))
        print("len(test_dataset.targets):", len(test_dataset.targets))
        print("len(train loader):", len(train))
        print("len(test loader):", len(test))
        return train, test

    @staticmethod
    def get_transform():
        return transforms.Compose([
            transforms.ToPILImage(),
            SequentialMEDMNIST50.TRANSFORM,
        ])

    @set_default_from_args("backbone")
    def get_backbone():
        return "resnet18"

    @staticmethod
    def get_loss():
        return F.cross_entropy

    @staticmethod
    def get_normalization_transform():
        return transforms.Normalize(SequentialMEDMNIST50.MEAN, SequentialMEDMNIST50.STD)

    @staticmethod
    def get_denormalization_transform():
        return DeNormalize(SequentialMEDMNIST50.MEAN, SequentialMEDMNIST50.STD)

    @set_default_from_args("n_epochs")
    def get_epochs(self):
        return 50

    @set_default_from_args("batch_size")
    def get_batch_size(self):
        return 32

    def get_class_names(self):
        if getattr(self, "class_names", None) is not None:
            return self.class_names
        self.class_names = [f"class_{i}" for i in range(self.N_CLASSES)]
        return self.class_names