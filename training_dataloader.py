from torch.utils.data import DataLoader
from training_dataset import TrainingDataset

train_dataset = TrainingDataset(data_path="preprocessed_training_data.pt")

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=0,
    pin_memory=False,
)