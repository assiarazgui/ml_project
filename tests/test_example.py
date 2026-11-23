import pytest

from model_pipeline import prepare_data


def test_prepare_data_rejects_invalid_test_size():
    with pytest.raises(ValueError):
        prepare_data("adult.zip", test_size=1.5)
