import torch
from torch.nn import Module

def predict(model: Module, data):
    model.eval()

    with torch.no_grad():
        output = model(data.x, data.edge_index)
        prediction = torch.argmax(output, dim=1)

    return prediction

def accuracy(predictions, labels, mask):
    selected_predictions = predictions[mask]
    selected_labels = labels[mask]

    correct = selected_predictions == selected_labels
    
    accuracy = correct.float().mean()
    return accuracy

