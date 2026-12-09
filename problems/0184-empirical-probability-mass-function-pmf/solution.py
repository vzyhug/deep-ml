def empirical_pmf(samples):
    """
    Given an iterable of integer samples, return a list of (value, probability)
    pairs sorted by value ascending.
    """
    # TODO: Implement the function
    total_samples = len(samples)
    if total_samples == 0:
        return []
    else:
        # Count occurrences of each unique value
        counts = {}
        for sample in samples:
            if sample in counts:
                counts[sample] += 1
            else:
                counts[sample] = 1

        # Calculate probabilities and create the list of (value, probability) pairs
        pmf = [(value, count / total_samples) for value, count in counts.items()]

        # Sort by value ascending
        pmf.sort(key=lambda x: x[0])

        return pmf
    