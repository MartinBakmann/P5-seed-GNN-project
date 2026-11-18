from torch import Tensor
import torch


def calculate_seed_agreement_matrix(results: list[dict]) -> Tensor:
    if not results:
        raise ValueError("No results provided")

    predictions = torch.stack([
        torch.as_tensor(run_result["predictions"]["discrete"])
        for run_result in results
    ]) # Creates a tensor of [seeds, nodes]

    num_seeds = predictions.shape[0]

    agreement_matrix = torch.zeros(
        (num_seeds, num_seeds)
    )

    for row in range(num_seeds):
        for column in range(num_seeds):
            same_predictions = (
                predictions[row] == predictions[column]
            )

            agreement_matrix[row, column] = (
                same_predictions.float().mean()
            )

    return agreement_matrix