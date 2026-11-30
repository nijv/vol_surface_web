import pytest

from volsurf import fit_smiles
from volsurf.data import SyntheticProvider


@pytest.fixture(scope="session")
def synthetic():
    prov = SyntheticProvider(seed=11)
    return prov, prov.fetch("SYN")


@pytest.fixture(scope="session")
def result(synthetic):
    return fit_smiles(synthetic[1])
