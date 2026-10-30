import torch
from torch import Tensor
from torch.nn import Module


def predict(model: Module, data):
    model.eval()

    with torch.no_grad():
        output = model(data.x, data.edge_index)
        prediction = torch.argmax(output, dim=1)    # For each prediction vector, pick the "most confident" guess

    return output, prediction


def global_accuracy(predictions, labels, mask):
    # Use mask to only keep data from relevant nodes (training/validation/testing)
    selected_predictions = predictions[mask]
    selected_labels = labels[mask]

    # All correctly guessed classes are True (TP + TN)
    correct = selected_predictions == selected_labels

    # Turning all True values from the boolean Tensor into floats, and returning the mean/average
    # (TP+TN)/Total
    return correct.float().mean()


# 2nd-deg tensor showing predicted va actual class prediction
def conf_mat(predictions: Tensor, labels: Tensor, mask: Tensor):
    # Extract only relevant values
    y_true = labels[mask]
    y_pred = predictions[mask]

    num_classes = int(labels.max().item() + 1)

    # Create a list of flat indexes. Turns a 2d coordinate into a single number, basically enumerating the coordinate
    flat_indices = y_true * num_classes + y_pred # base for the matrix. Each row is a true class, each column is a predicted class

    # Count how many instances of each number occurs. This will give a flat vector which is reshaped into the matrix
    confusion = torch.bincount(flat_indices, minlength=num_classes**2).reshape(num_classes, num_classes)

    return confusion

def multiple_conf_mat(predictions: Tensor, labels: Tensor, mask: Tensor):
    # given a a set of models/predictions, calculate the confusion matrices, and aggregate them in a [num_seeds,num_classes,num_classes] tensor
    pass


