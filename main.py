import torch
from torch.utils.tensorboard import SummaryWriter
import os
import pandas as pd
from time import time
from datetime import datetime

from config import Config
from train import train
from test import test

EPOCH=100

start_time = time()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

config = Config()
dataset = config.dataset()
model = config.model(num_users=len(dataset.user_encoder.classes_), num_movies=len(dataset.movie_encoder.classes_), embedding_size=64).to(device)

# Prepare a tensorboard writer
experiment = f"runs/{dataset.name}_{model.name}_experiment_"
experiment_number = 1
while os.path.exists(f"{experiment}{experiment_number}"):
    experiment_number += 1

experiment_path = f"{experiment}{experiment_number}"
print(f"Experiment: {experiment_path}")
print(f"Seed: {config.seed}")
writer = SummaryWriter(experiment_path)

# Get a random sample for tensorboard net display
dataiter = iter(dataset.train_loader)
sample_iter = next(dataiter)
labels = sample_iter["ratings"].to(torch.float32).to(device)
sample_data = None
if model.name == "mf" or model.name == "ncf":
    sample_data = (sample_iter["users"].to(device), sample_iter["movies"].to(device))
elif model.name == "tncf-hod":
    sample_data = (sample_iter["users"].to(device), sample_iter["movies"].to(device), sample_iter["hods"].to(device))
elif model.name == "tncf-dow":
    sample_data = (sample_iter["users"].to(device), sample_iter["movies"].to(device), sample_iter["dows"].to(device))
elif model.name == "tncf-dom":
    sample_data = (sample_iter["users"].to(device), sample_iter["movies"].to(device), sample_iter["doms"].to(device))
else:
    sample_data = (sample_iter["users"].to(device), sample_iter["movies"].to(device), sample_iter["hods"].to(device), sample_iter["dows"].to(device), sample_iter["doms"].to(device))

writer.add_graph(model, sample_data)
writer.flush()

# Train
train_start_time = time()
train(model, dataset.train_loader, dataset.val_loader, epoch=EPOCH, writer=writer, experiment_path=experiment_path)
train_end_time = time()
train_duration = train_end_time - train_start_time
print(f"Train duration: {train_duration}s")

# Test
test_start_time = time()
test(model, dataset.val_loader, config.k)
test_end_time = time()
test_duration = test_end_time - test_start_time
print(f"Test duration: {test_duration}s")

writer.flush()
writer.close()

end_time = time()
duration = end_time - start_time
print(f"Execution duration: {duration}s")
