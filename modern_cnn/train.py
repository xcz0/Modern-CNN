## Standard libraries
import os
from pathlib import Path

## PyTorch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from loguru import logger

from model import ClassifyModule
from data_module import CIFARDataModule

CHECKPOINT_PATH = Path("./saved_models")


def train_model(model_name, recorder, save_name=None, **kwargs):
    """
    Inputs:
        model_name - Name of the model you want to run. Is used to look up the class in "model_dict"
        save_name (optional) - If specified, this name will be used for creating the checkpoint and logging directory.
    """
    if save_name is None:
        save_name = model_name

    # Create a PyTorch Lightning trainer with the generation callback
    trainer = Trainer(
        default_root_dir=CHECKPOINT_PATH / save_name,  # Where to save models
        accelerator="auto",
        devices=1,  # How many GPUs/CPUs we want to use
        max_epochs=180,  # How many epochs to train for if no patience is set
        callbacks=[
            ModelCheckpoint(
                save_weights_only=True, mode="max", monitor="val_acc"
            ),  # Save the best checkpoint based on the maximum val_acc recorded. Saves only weights and not optimizer
            LearningRateMonitor("epoch"),
        ],  # Log learning rate every epoch
        enable_progress_bar=True,
        deterministic=True,  # To be reproducable
        logger=recorder,
    )

    # Check whether pretrained model exists. If yes, load it and skip training
    pretrained_filename = CHECKPOINT_PATH / (save_name + ".ckpt")
    dm = CIFARDataModule()
    if pretrained_filename.is_file():
        logger.info(f"Found pretrained model at {pretrained_filename}, loading...")
        model = ClassifyModule.load_from_checkpoint(
            pretrained_filename
        )  # Automatically loads the model with the saved hyperparameters
    else:
        model = ClassifyModule(
            model_name=model_name, num_classes=dm.num_classes, **kwargs
        )
        trainer.fit(model, dm)
        model = ClassifyModule.load_from_checkpoint(
            trainer.checkpoint_callback.best_model_path
        )  # Load best checkpoint after training

    # Test best model on validation and test set
    val_result = trainer.validate(datamodule=dm)
    test_result = trainer.test(datamodule=dm)
    result = {"test": test_result[0]["test_acc"], "val": val_result[0]["test_acc"]}

    return model, result


if __name__ == "__main__":
    seed_everything(42, workers=True)
    model, result = train_model(
        "ResNet",
        recorder=TensorBoardLogger(
            save_dir=os.getcwd(), version=1, name="lightning_logs"
        ),
        optimizer_name="SGD",
        optimizer_hparams={"lr": 0.1, "momentum": 0.9, "weight_decay": 5e-4},
    )
    logger.info(result)
