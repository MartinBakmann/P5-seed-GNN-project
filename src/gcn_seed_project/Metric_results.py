from .evaluation import accuracy


def compute_general_metrics(predictions, data):
    """Accuracy on each of the three standard splits for one trained model.

    The keys match the column names that run_seed_experiment already puts in
    each run result, so the returned dict can be merged straight into it.
    """
    return {
        "train_accuracy": accuracy(predictions, data.y, data.train_mask),
        "val_accuracy": accuracy(predictions, data.y, data.val_mask),
        "test_accuracy": accuracy(predictions, data.y, data.test_mask)
    }
#fix name
