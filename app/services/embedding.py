def cosine(left: list[float], right: list[float]) -> float:
    """Dot product of unit vectors. Dimensions must have been validated by the index."""
    if len(left) != len(right):
        raise ValueError('Embedding dimensions differ; rebuild the index.')
    return sum(a * b for a, b in zip(left, right))
