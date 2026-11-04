from torch import Tensor

import matplotlib.pyplot as plt


def plot_seed_agreement_heatmap(
    agreement_matrix: Tensor,
    seeds: list[int]
):
    fig, ax = plt.subplots()

    heatmap = ax.imshow( # Creates an image
        agreement_matrix,
        cmap="RdYlGn", # RedYellowGreen colour map
        vmin=0,
        vmax=1,
        aspect="auto" # Shape of the cells
    )

    ax.set_xticks(range(len(seeds))) # Seed labels along x-axis
    ax.set_xticklabels(seeds)

    ax.set_yticks(range(len(seeds))) # Seed labels along y-axis
    ax.set_yticklabels(seeds)

    ax.set_xlabel("Seed") # Main x-axis name
    ax.set_ylabel("Seed") # Main y-axis name
    ax.set_title("Seed Prediction Agreement") # Title

    fig.colorbar(heatmap, ax=ax) # Colorbar on the right side

    return fig # Returning the entire figure to be shown