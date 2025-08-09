import os
import random
import numpy as np

from torchvision import transforms, datasets
from PIL import Image
from torch.utils.data import Dataset


def construct_datasets(args, dataset, data_path):
    if dataset == 'CIFAR10':
        data_mean = (0.4914, 0.4822, 0.4465)
        data_std = (0.2023, 0.1994, 0.2010)
        transform_train = transforms.Compose([
            #transforms.RandomCrop(32, padding=4),
            #transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std), ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std), ])

        trainset = CIFAR10(root=data_path, train=True, download=True, transform=transform_train)
        trainset.data_mean = data_mean
        trainset.data_std = data_std

        testset= CIFAR10(root=data_path, train=False, download=True, transform=transform_test)
        testset.data_mean = data_mean
        testset.data_std = data_std

        num_classes = 10
        img_size = 32

    elif dataset == 'CIFAR100':
        data_mean = (0.5071, 0.4867, 0.4408)
        data_std = (0.2675, 0.2565, 0.2761)
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std), ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std), ])

        trainset = CIFAR100(root=data_path, train=True, download=True, transform=transform_train)
        trainset.data_mean = data_mean
        trainset.data_std = data_std

        testset= CIFAR100(root=data_path, train=False, download=True, transform=transform_test)
        testset.data_mean = data_mean
        testset.data_std = data_std

        num_classes = 100
        img_size = 32

    elif dataset == 'ImageNet100':
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()])

        transform_test = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor()])

        trainset = SubsetImageFolder(root=os.path.join(data_path, 'imagenet100/train'), transform=transform_train)
        testset = SubsetImageFolder(root=os.path.join(data_path, 'imagenet100/val'), transform=transform_test)

        num_classes = 100
        img_size = 224

    else:
        raise NotImplementedError("Not support!")

    return trainset, testset, num_classes, img_size


class CIFAR10(datasets.CIFAR10):
    """Super-class CIFAR10 to return image ids with images."""
    def __getitem__(self, index):
        """
        Returns: (image, target, idx) where target is index of the target class.
        """
        img, target = self.data[index], self.targets[index]

        # doing this so that it is consistent with all other datasets to return a PIL Image
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, index

    def get_target(self, index):
        """
        Returns: (target, idx) where target is class_index of the target class.
        """
        target = self.targets[index]

        if self.target_transform is not None:
            target = self.target_transform(target)

        return target, index


class CIFAR100(datasets.CIFAR100):
    """Super-class CIFAR100 to return image ids with images."""
    def __getitem__(self, index):
        """
        Returns: (image, target, idx) where target is index of the target class.
        """
        img, target = self.data[index], self.targets[index]

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, index

    def get_target(self, index):
        """
        Returns: (target, idx) where target is class_index of the target class.
        """
        target = self.targets[index]

        if self.target_transform is not None:
            target = self.target_transform(target)

        return target, index


class SubsetImageFolder(datasets.ImageFolder):
    def __init__(self, root, transform=None, target_transform=None, subset_percentage=1.0):
        super(SubsetImageFolder, self).__init__(
            root, transform=transform, target_transform=target_transform
        )
        self.subset_percentage = subset_percentage
        self._create_subset()

    def _create_subset(self):
        self.subset_indices = []
        labels = self.targets
        unique_labels = set(labels)

        for label in unique_labels:
            label_indices = [i for i, l in enumerate(labels) if l == label]
            subset_size = max(1, int(len(label_indices) * self.subset_percentage))
            subset_indices = random.sample(label_indices, subset_size)
            self.subset_indices.extend(subset_indices)
        random.shuffle(self.subset_indices)

    def __len__(self):
        return len(self.subset_indices)

    def __getitem__(self, index):
        subset_index = self.subset_indices[index]
        image, label = super(SubsetImageFolder, self).__getitem__(subset_index)
        return image, label, subset_index


def targetData(dataset, targetclass, targetids):
    ids = []
    for i in range(len(dataset)):
        if dataset[i][1] == targetclass:
          ids.append(i)

    return [ids[x] for x in targetids]