# File for notes to self

## Evaluation

When calculating evaluation metrics, such as recall, precision and f1, we need to first calculate it for every individual class.
We can the aggregate these in whatever way later if we want.
    NOTE: Funnily enough, there is something called micro-averaging f1-scoring,
        where you pool all TP, FP and FN scores from all classes, and then compute a global precision/recall.
        Using the global precision/recall to calculate an f1-score is mathematically equivalent to calculating the accuracy

If we want to do things like One-vs-Rest (OvR) ROC / PR Curves, we need explicit prediction scores,
not the locked `argmax`.