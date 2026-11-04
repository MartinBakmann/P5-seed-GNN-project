from torch import Tensor
import torch


def calculate_node_agreement(results: list[dict]) -> Tensor:
    if not results:
        raise ValueError("No results provided")

    predictions = torch.stack([
        torch.as_tensor(run_result["predictions"])
        for run_result in results
    ]) # Creates a tensor of [seeds, nodes]

    node_agreement = []

    for node_predictions in predictions.T: # Predictions for one node across all seeds
        _, counts = torch.unique( # Uses "_" because we don't need the first returned value of torch.unique
            node_predictions,
            return_counts=True
        )

        agreement = counts.max() / predictions.shape[0]
        node_agreement.append(agreement)

    return torch.stack(node_agreement)