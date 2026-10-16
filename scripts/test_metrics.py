from gcn_seed_project import (
    loaders,
    cfg,
    GCN
)
from gcn_seed_project.evaluation import *

def get_predictions():
    model = GCN(
        in_channels = dataset.num_node_features,
        hidden_channels = cfg.HIDDEN_CHANNELS,
        out_channels = dataset.num_classes,
        dropout = cfg.DROPOUT,
    )

    model.load_state_dict(torch.load(cfg.MODELS_ROOT / "best_model.pt", weights_only=True))
    return predict(model, data)


def main():
    predictions = get_predictions()
    cm = conf_mat(predictions, data.y, data.test_mask)
    acc = global_accuracy(predictions, data.y, data.test_mask)

    print(f"Confusion Matrix:\n{cm}\n\n")
    total_cm_acc = 0
    sum_cm = cm.sum()

        # NOTE: These are *per class*. We likely need to aggregate them later, in some way, maybe
    # Note on metrics (from Lecture 7 slides):
        # Precision: Prob. that a node who has this class was classified correctly
        # Recall (Sensitivity): If a node has this class; how often model guess this class
        # Specificity: When the true class is some other class, how often does the classifier pick some other class (doesn't matter if the other class is correct)
        # F1: "harmonic mean" of precision and recall.

    for cls in range(dataset.num_classes):
            # Python list slicing: [start:stop:step]. So, [cls:] = all elements starting from index cls.
                # Defaults: start=0, stop=len, step=1
            # Tensor slicing: Tensors are multidimensional, so each dimension gets its own start:stop:step numbers.
                # [:2, 1:3] = [0:2:1, 1:3:1] for a 2nd-order tensor (a matrix)
                # [cls, :] = [cls:len:1 , 1:len:1] = "take every entry(1:len:1) of the cls'th row(cls:len:1)"

        sum_row = cm[cls, :].sum()      # number of times this class actually occurred
        sum_col = cm[:, cls].sum()      # number of times this class was picked by the classifier

        tp = cm[cls, cls]       # true positive: model classified correctly
        tn = sum_cm - sum_row - sum_col + tp    # model correctly identified that the node was some other class
        fn = sum_row - tp       # model guessed some other class, when it should have guessed this class
        fp = sum_col - tp       # model guessed this class, when it should have guessed some other class

        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        cls_acc = (tp + tn) / (tp + tn + fp + fn); total_cm_acc += cls_acc
        specificity = tn / (tn + fp)
        f1 = 2 * precision * recall / (precision + recall)

        print(f"For class {cls}")
        print(f"\tPrecision: {precision}")
        print(f"\tRecall: {recall}")
        print(f"\tF1: {f1}")
        print(f"\tSpecificity: {specificity}")
        print(f"\tAccuracy: {cls_acc}\n\n")

    print(f"Global Accuracy:\t{acc}\n"
          f"Macro Accuracy: \t{total_cm_acc / dataset.num_classes}")

if __name__ == "__main__":
    dataset, data = loaders.load_planetoid(cfg.DATA_ROOT, cfg.DATASETS["Cora"])
    main()
