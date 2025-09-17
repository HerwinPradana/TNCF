import torch
import torch.nn as nn
import torch.optim as optim
from earlystopping import EarlyStopping

def train(model, test_loader, val_loader, epoch=1, writer=None, experiment_path=None):
    loss_func = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    early_stopping = EarlyStopping(patience=5, delta=0.01)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for epoch in range(epoch):
        running_loss = 0.0
        avg_vloss = 0.0
        for i, train_data in enumerate(test_loader, 0):
            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            labels = (train_data["ratings"].to(torch.float32).to(device)) # We assume ratings is already 1-dimensional
            outputs = None
            if model.name == "mf" or model.name == "ncf":
                outputs = model(train_data["users"].to(device), train_data["movies"].to(device))
            elif model.name == "tncf-hod":
                outputs = model(train_data["users"].to(device), train_data["movies"].to(device), train_data["hods"].to(device))
            elif model.name == "tncf-dow":
                outputs = model(train_data["users"].to(device), train_data["movies"].to(device), train_data["dows"].to(device))
            elif model.name == "tncf-dom":
                outputs = model(train_data["users"].to(device), train_data["movies"].to(device), train_data["doms"].to(device))
            else:
                outputs = model(train_data["users"].to(device), train_data["movies"].to(device), train_data["hods"].to(device), train_data["dows"].to(device), train_data["doms"].to(device))

            # Reshape the model output to match the target"s shape by removing the singleton dimension.
            outputs = outputs.squeeze()

            loss = loss_func(outputs, labels) # compare the probabilities (batch x n_class x 1) vs actual class (batch x 1)
            loss.backward() # save the gradients to the output tensors by tracing their computation graphs
            optimizer.step() # apply the gradients saved within the tensors

            # print statistics
            running_loss += loss.sum().item()
            if i % 1000 == 999:
                running_vloss = 0.0

                # In evaluation mode, some model specific operations can be omitted eg. dropout layers
                model.train(False) # Switching to evaluation mode, eg. turning off regularization
                for j, val_data in enumerate(val_loader, 0):
                    val_labels = (val_data["ratings"].to(torch.float32).to(device))
                    val_outputs = None
                    if model.name == "mf" or model.name == "ncf":
                        val_outputs = model(val_data["users"].to(device), val_data["movies"].to(device))
                    elif model.name == "tncf-hod":
                        val_outputs = model(val_data["users"].to(device), val_data["movies"].to(device), val_data["hods"].to(device))
                    elif model.name == "tncf-dow":
                        val_outputs = model(val_data["users"].to(device), val_data["movies"].to(device), val_data["dows"].to(device))
                    elif model.name == "tncf-dom":
                        val_outputs = model(val_data["users"].to(device), val_data["movies"].to(device), val_data["doms"].to(device))
                    else:
                        val_outputs = model(val_data["users"].to(device), val_data["movies"].to(device), val_data["hods"].to(device), val_data["dows"].to(device), val_data["doms"].to(device))
                    val_outputs = val_outputs.squeeze()

                    vloss = loss_func(val_outputs, val_labels)
                    running_vloss += vloss.item()
                model.train(True) # Switching back to training mode, eg. turning on regularisation

                avg_loss = running_loss / 1000
                avg_vloss = running_vloss / len(val_loader)
                #print(f"Epoch: {epoch+1} | Batch: {i+1} | Avg. Loss: {avg_vloss}")

                if writer is not None:
                    writer.add_scalars(
                        "Training vs Validation Loss",
                        {"Training" : avg_loss, "Validation" : avg_vloss},
                        epoch * len(test_loader) + i
                    )
                running_loss = 0.0
        early_stopping(avg_vloss, model)
        if early_stopping.early_stop:
            # print("Early stopping")
            print(f"Epoch: {epoch+1}")
            break

    if writer is not None:
        writer.flush()
    # print("Finished Training")

    if experiment_path is not None:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        checkpoint_path = f"{experiment_path}/checkpoint.pth"
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved to: {checkpoint_path}")
