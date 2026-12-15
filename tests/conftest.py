import numpy as np
import pytest


@pytest.fixture(scope="session")
def generated_test_data():
    """A reproducible multilabel problem with unequal label frequencies."""
    rng = np.random.default_rng(2024)
    probabilities = rng.uniform(size=(512, 12)) * np.linspace(0.1, 0.95, 12)
    labels = rng.binomial(1, probabilities).astype(float)
    return {
        "y_val": labels[:256],
        "y_proba_val": probabilities[:256],
        "y_test": labels[256:],
        "y_proba_test": probabilities[256:],
    }
