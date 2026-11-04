from torch import Tensor

import matplotlib.pyplot as plt


def plot_seed_agreement_heatmap(
    agreement_matrix: Tensor,
    seeds: list[int]
):
    fig, ax = plt.subplots()

    heatmap = ax.imshow( # Creates the agreement matrix as an image
        agreement_matrix,
        cmap="RdYlGn", # The colour map RedYellowGreen
        vmin=agreement_matrix.min(),
        vmax=agreement_matrix.max(),
        aspect="auto" # Shape of the cells
    )

    ax.set_xticks(
        range(0, len(seeds), 3)
    ) # Create labels along the x-axis for every third seed
    ax.set_xticklabels(seeds[::3])

    ax.set_yticks(
        range(0, len(seeds), 3)
    ) # Create labels along the y-axis for every third seed
    ax.set_yticklabels(seeds[::3])

    ax.set_xlabel("Seed") # Main x-axis name
    ax.set_ylabel("Seed") # Main y-axis name
    ax.set_title("Seed Prediction Agreement") # Title

    fig.colorbar(
        heatmap,
        ax=ax
    ) # Colorbar on the right side

    return fig # Returning the entire figure to be shown