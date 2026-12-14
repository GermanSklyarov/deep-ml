import math
from math import log2
from collections import Counter

def calculate_entropy(examples: list[dict], target_attr: str) -> float:
    counts = Counter(
        example[target_attr] for example in examples
    )

    n = len(examples)

    return -sum(
        (count / n) * log2(count / n)
        for count in counts.values()
    )

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""

    total_entropy = calculate_entropy(examples, target_attr)
    n = len(examples)

    values = set(
        example[attr] for example in examples
    )

    weighted_entropy = 0.0

    for value in sorted(values):
        subset = [
            example for example in examples
            if example[attr] == value
        ]

        weighted_entropy += (
            len(subset) / n
            * calculate_entropy(subset, target_attr)
        )

    return total_entropy - weighted_entropy

def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    # Your code here
    counts = Counter(
        example[target_attr] for example in examples
    )

    return min(
        counts,
        key=lambda label: (-counts[label], label)
    )

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    # Your code here
    labels = [
        example[target_attr] for example in examples
    ]

    # Base case 1: pure node
    if len(set(labels)) == 1:
        return labels[0]

    # Base case 2: no remaining attributes
    if not attributes:
        return majority_class(examples, target_attr)

    # Select the attribute with maximum information gain
    best_attribute = max(
        attributes,
        key=lambda attr: calculate_information_gain(
            examples, attr, target_attr
        )
    )

    tree = {best_attribute: {}}

    remaining_attributes = [
        attr for attr in attributes
        if attr != best_attribute
    ]

    values = sorted({
        example[best_attribute]
        for example in examples
    })

    # Recursively build branches
    for value in values:
        subset = [
            example for example in examples
            if example[best_attribute] == value
        ]

        tree[best_attribute][value] = learn_decision_tree(
            subset,
            remaining_attributes,
            target_attr
        )

    return tree