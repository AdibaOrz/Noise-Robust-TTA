import os
import random

import torch.utils.data
from torchvision import transforms
import numpy as np

from .CIFAR10Dataset import CIFAR10Dataset

NOISY_CLASS_IDX = 10000

class NoisyDataset(torch.utils.data.Dataset):
    def __init__(self, root_path, base='cifar10', domains=None, transform='src', distribution='real',
                 noisy_data='original', noisy_data_size=None):
        # TODO: Multi-domain support (if needed)
        self.root_path = root_path
        self.domains = domains
        self.transform = transform
        self.distribution = distribution
        self.noisy_data = noisy_data
        self.noisy_data_size = noisy_data_size

        if base == 'cifar10':
            self.base_dataset = CIFAR10Dataset(
                file_path=os.path.join(self.root_path, 'CIFAR-10-C'),
                domains=[domains],
                transform=transform,
                distribution=distribution,
            )
            self.img_size = 32
        else:
            raise NotImplementedError
        self.mode = transform   # 'src' or 'val' for __getitem__
        self.transform = self.base_dataset.transform

        # Only implemented for CIFAR10 base dataset, other noises not implemented
        if self.noisy_data == 'cifar100':
            path = os.path.join(self.root_path, 'CIFAR-100-C', 'origin')
            data = np.load(os.path.join(path, 'original.npy'))
            data = np.transpose(data, (0, 3, 1, 2))
            data = data.astype(float) / 255.0

            if self.noisy_data_size is not None:
                data = self.resample(data, self.noisy_data_size)

            tr = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor()
            ])
            data = np.array([tr(torch.Tensor(img)).numpy() for img in data])

            noisy_stream = data
        elif self.noisy_data == 'mnist':
            path = os.path.join(self.root_path, "MNIST-C", "identity")
            data = np.load(os.path.join(path, "test_images.npy"))
            data = np.transpose(data, (0, 3, 1, 2))
            data = data.astype(float) / 255.0

            if self.noisy_data_size is not None:
                data = self.resample(data, self.noisy_data_size)

            tr = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Grayscale(3),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
            ])
            data = np.array([tr(torch.Tensor(img)).numpy() for img in data])

            noisy_stream = data
        elif self.noisy_data == 'uniform':
            rng = np.random.default_rng()
            noisy_stream = np.float32(rng.random(size=(self.noisy_data_size, 3, self.img_size, self.img_size)))
        elif self.noisy_data == 'repeat':
            noisy_stream = self.base_dataset.features.numpy()
        elif self.noisy_data == 'original':
            noisy_stream = None # Won't be used
        else:
            raise NotImplementedError

        if self.noisy_data =='original' or self.transform == 'src':
            self.dataset = self.base_dataset.dataset
        else:
            noisy_dataset = torch.utils.data.TensorDataset(
                torch.from_numpy(noisy_stream),  
                torch.from_numpy(NOISY_CLASS_IDX * np.ones((len(noisy_stream)))),
                torch.from_numpy(np.array(np.zeros((len(noisy_stream))))))
            if self.domains is None:
                self.dataset = noisy_dataset
            else:
                self.dataset = torch.utils.data.ConcatDataset([noisy_dataset, self.base_dataset.dataset])

        self.shuffle_distribution()
    
    def resample(self, data, size):
        if size == len(data):
            return data
        elif size < len(data):
            return data[random.sample(range(len(data)), size)]
        else:
            remainder = data[random.sample(range(len(data)), size % len(data))]
            repeat = np.tile(data, (int(size / len(data)), 1, 1, 1))
            return np.concatenate((repeat, remainder), axis=0)
    
    def __len__(self):
        return len(self.dataset)

    def get_num_domains(self):
        return len(self.domains)

    def __getitem__(self, idx):
        if isinstance(idx, torch.Tensor):
            idx = idx.item()

        data = self.dataset[idx]
        if len(data) == 3:
            img, cl, dl = data
        elif len(data) == 2:
            img, cl, dl = data[0], torch.tensor(data[1]), torch.tensor(0)  # avoid errors on torch.stack()
        else:
            raise NotImplementedError

        if int(cl) != int(NOISY_CLASS_IDX) or self.mode == 'val':  # prevent cropping/flipping OOD data
            if self.transform:
                img = self.transform(img)

        return img, cl, dl

    def shuffle_distribution(self):
        # Originally there's a config variable n_samples, skipped here
        if self.distribution == 'real':
            return

        features = []
        class_labels = []
        domain_labels = []
        for feat, cls, do in self.dataset:
            features.append(feat)
            class_labels.append(cls)
            domain_labels.append(do)

        features = torch.stack(features)
        class_labels = torch.stack(class_labels)
        domain_labels = torch.stack(domain_labels)

        rng = np.random.default_rng()
        permutation = rng.permutation(len(class_labels))

        features = features[permutation]
        class_labels = class_labels[permutation]
        domain_labels = domain_labels[permutation]

        self.dataset = torch.utils.data.TensorDataset(
            features,
            class_labels,
            domain_labels,
        )

if __name__ == "__main__":
    tmp = NoisyDataset(root_path='./dataset', distribution='random', noisy_data='cifar100', transform='val', domains='brightness-5')
    tmp.shuffle_distribution()