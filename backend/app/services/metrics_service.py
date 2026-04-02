import editdistance


def compute_cer(predicted: str, ground_truth: str) -> float:
    """Character Error Rate — lower is better, 0.0 = perfect match."""
    if not ground_truth:
        return 0.0
    return editdistance.eval(predicted.upper(), ground_truth.upper()) / len(ground_truth)


def compute_prr(predictions: list[str], ground_truths: list[str]) -> float:
    """Plate Recognition Rate — higher is better, 1.0 = all plates correct."""
    if not ground_truths:
        return 0.0
    correct = sum(
        p.upper() == g.upper() for p, g in zip(predictions, ground_truths)
    )
    return correct / len(ground_truths)
