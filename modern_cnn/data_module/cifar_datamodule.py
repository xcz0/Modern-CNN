## PyTorch
from torch.utils.data import random_split, DataLoader

# Torchvision
from torchvision.datasets import CIFAR10
from torchvision import transforms

from lightning import LightningDataModule


class CIFARDataModule(LightningDataModule):
    def __init__(self, data_dir: str = "./data"):
        super().__init__()
        self.data_dir = data_dir
        self.num_classes = 10

    def prepare_data(self):
        # download
        train_dataset = CIFAR10(root=self.data_dir, train=True, download=True)
        CIFAR10(root=self.data_dir, train=False, download=True)
        self.DATA_MEANS = (train_dataset.data / 255.0).mean(axis=(0, 1, 2))
        self.DATA_STD = (train_dataset.data / 255.0).std(axis=(0, 1, 2))

    def setup(self, stage: str):
        # Assign train/val datasets for use in dataloaders
        test_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(self.DATA_MEANS, self.DATA_STD),
            ]
        )
        # For training, we add some augmentation. Networks are too powerful and would overfit.
        train_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomResizedCrop(
                    (32, 32), scale=(0.8, 1.0), ratio=(0.9, 1.1)
                ),
                transforms.ToTensor(),
                transforms.Normalize(self.DATA_MEANS, self.DATA_STD),
            ]
        )
        # Loading the training dataset. We need to split it into a training and validation part
        # We need to do a little trick because the validation set should not use the augmentation.
        if stage == "fit":
            train_dataset = CIFAR10(
                root=self.data_dir, train=True, transform=train_transform
            )
            val_dataset = CIFAR10(
                root=self.data_dir, train=True, transform=test_transform
            )
            self.train_set, _ = random_split(train_dataset, [45000, 5000])
            _, self.val_set = random_split(val_dataset, [45000, 5000])

        # Assign test dataset for use in dataloader(s)
        if stage == "test":
            self.test_set = CIFAR10(
                root=self.data_dir, train=False, transform=test_transform
            )

        if stage == "predict":
            self.predict_set = CIFAR10(
                root=self.data_dir, train=False, transform=test_transform
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=32,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            num_workers=4,
        )

    def val_dataloader(self):  # -> DataLoader[Any]:
        return DataLoader(
            self.val_set, batch_size=32, shuffle=False, drop_last=False, num_workers=4
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set, batch_size=32, shuffle=False, drop_last=False, num_workers=4
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_set,
            batch_size=32,
            shuffle=False,
            drop_last=False,
            num_workers=4,
        )


if __name__ == "__main__":
    from pytorch_lightning import seed_everything

    seed_everything(42)
    dm = CIFARDataModule()
    dm.prepare_data()
    dm.setup("fit")
    print(dm.DATA_MEANS, dm.DATA_STD)
    batch = next(iter(dm.train_dataloader()))
    print(batch[0].shape, batch[1].shape)
    print("Batch mean", batch[0].mean(dim=[0, 2, 3]))
    print("Batch std", batch[0].std(dim=[0, 2, 3]))
