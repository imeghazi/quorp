import gzip
import json
import os

import pytest

DATA = os.path.join(os.path.dirname(__file__), "data")


def _load(name):
    with gzip.open(os.path.join(DATA, name), "rt") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def decode_golden():
    return _load("decode_golden.json.gz")


@pytest.fixture(scope="session")
def e2e_golden():  # legacy sampler (NumpyFastRunner(legacy_sampling=True))
    return _load("e2e_golden.json.gz")


@pytest.fixture(scope="session")
def e2e_golden_sfc64():
    return _load("e2e_golden_sfc64.json.gz")
