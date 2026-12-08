from src.features.feature_builder import FEATURE_NAMES, build_feature_row


def test_feature_schema_is_stable():
    row = build_feature_row("machine learning", "machine learning models", 1.2, 0.8)
    assert len(row) == len(FEATURE_NAMES) == 6
    assert row[4] == 1.0
