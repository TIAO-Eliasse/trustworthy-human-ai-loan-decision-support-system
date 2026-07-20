from __future__ import annotations

import pandas as pd
import pytest

from loan_ai.feature_engineering.encoding import TargetEncoder, build_categorical_encoder
from loan_ai.utils.exceptions import PipelineError


def test_target_encoder_fit_transform_roundtrip() -> None:
    encoder = TargetEncoder()
    y_train = pd.Series([" Approved", " Rejected", " Rejected"])

    encoded = encoder.fit_transform(y_train)

    assert set(encoded.tolist()) == {0, 1}
    assert encoder.classes_ == ["Approved", "Rejected"]


def test_target_encoder_transform_before_fit_raises() -> None:
    encoder = TargetEncoder()

    with pytest.raises(PipelineError):
        encoder.transform(pd.Series(["Approved"]))


def test_target_encoder_unseen_class_raises() -> None:
    encoder = TargetEncoder()
    encoder.fit(pd.Series(["Approved", "Rejected"]))

    with pytest.raises(PipelineError):
        encoder.transform(pd.Series(["Approved", "Pending"]))


def test_build_categorical_encoder_one_hot_shapes() -> None:
    encoder = build_categorical_encoder()
    df = pd.DataFrame({"education": ["Graduate", "Not Graduate", "Graduate"]})

    transformed = encoder.fit_transform(df)

    # Binary categorical -> single column due to drop="if_binary".
    assert transformed.shape == (3, 1)
