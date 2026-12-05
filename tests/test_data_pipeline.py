import pandas as pd
import pytest

from coolpredict_x.data.pipeline import (
    adapt_public_dataset,
    generate_synthetic_dataset,
    load_and_prepare_dataset,
)


def test_synthetic_reproducibility_and_provenance():
    df1 = generate_synthetic_dataset(rows=120, seed=42)
    df2 = generate_synthetic_dataset(rows=120, seed=42)
    pd.testing.assert_frame_equal(df1, df2)
    assert (df1["dataset_provenance"] == "SYNTHETIC").all()


def test_missing_value_imputation_and_temporal_detection():
    df = generate_synthetic_dataset(rows=120, seed=7)
    df.loc[5, "ambient_temp_c"] = None
    art = load_and_prepare_dataset(df, provenance="SYNTHETIC", dataset_name="test_ds")
    assert art.df_clean["ambient_temp_c"].isna().sum() == 0
    assert art.has_temporal_resolution is True
    assert len(art.version_hash) == 12


def test_public_dataset_adaptation():
    raw = pd.DataFrame({
        "cpu_utilization": [40.0, 75.0, 90.0] * 25,
        "outdoor_temp": [20.0, 28.0, 35.0] * 25,
    })
    adapted = adapt_public_dataset(raw, source_name="TestPublic")
    assert (adapted["dataset_provenance"] == "PUBLIC_SOURCED").all()
    assert "workload_intensity" in adapted.columns
    assert "recommended_cooling_method" in adapted.columns


def test_invalid_schema_raises():
    bad = pd.DataFrame({"foo": [1, 2, 3]})
    with pytest.raises(ValueError):
        load_and_prepare_dataset(bad)
