import matplotlib.pyplot as plt


def plot_seed_class_heatmap(metrics_by_seed, metric: str):

    seeds = list(metrics_by_seed.keys())
    classes = list(metrics_by_seed[seeds[0]].keys())

    percentages = [ # Cool way of doing nested array looping
        [
            metrics_by_seed[seed][class_name][f"{metric}"]
            for class_name in classes 
        ]
        for seed in seeds
    ]

    fig, ax = plt.subplots() 

    heatmap = ax.imshow( # Creates an image
        percentages, # The data the image is created on
        cmap="RdYlGn", # The color map Rd = Red, Yl = Yellow, Gn = Green, RdYlGn = RedYellowGreen
        vmin=0, # Min value since percentages
        vmax=1, # Max value since percentages
        aspect="auto" # Shape of the cells
    )

    for row in range(len(seeds)):
        for column in range(len(classes)):
            ax.text( # Adds the percentage number inside each cell
                column,
                row,
                f"{percentages[row][column]:.1f}%",
                ha="center",
                va="center"
            )

    ax.set_xticks(range(len(classes))) # Create labels along the x-axis for displaying the class numbers
    ax.set_xticklabels(classes)

    ax.set_yticks(range(len(seeds))) # Create labels along the y-axes for displaying the seed numbers
    ax.set_yticklabels(seeds)

    ax.set_xlabel("Class") # Main x-axis name
    ax.set_ylabel("Seed") # Main y-axis name
    ax.set_title(f"Per-class {metric} Across Seeds") # Title

    fig.colorbar(heatmap, ax=ax) # Colorbar on the right side

    return fig # returning the entire figure to be shown