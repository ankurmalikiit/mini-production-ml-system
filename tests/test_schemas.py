"""Pydantic contract: what is rejected and what is accepted."""
import pytest
from pydantic import ValidationError

from src.serving.schemas import MAX_BATCH, BatchRequest, CustomerFeatures


def test_valid_record(valid_record):
    assert CustomerFeatures(**valid_record).tenure == 1


def test_only_required_fields():
    m = CustomerFeatures(tenure=5, MonthlyCharges=70, Contract="One year")
    assert m.TotalCharges is None and m.gender is None


@pytest.mark.parametrize("field,value", [("tenure", -1), ("MonthlyCharges", -0.01), ("tenure", "abc"),
                                         ("SeniorCitizen", 2), ("TotalCharges", 1e12), ("Contract", "")])
def test_invalid_values_rejected(valid_record, field, value):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**valid_record, field: value})


@pytest.mark.parametrize("missing", ["tenure", "MonthlyCharges", "Contract"])
def test_required_fields(valid_record, missing):
    rec = {k: v for k, v in valid_record.items() if k != missing}
    with pytest.raises(ValidationError):
        CustomerFeatures(**rec)


def test_unknown_field_forbidden(valid_record):
    with pytest.raises(ValidationError):
        CustomerFeatures(**valid_record, tenur=3)


def test_whitespace_stripped(valid_record):
    assert CustomerFeatures(**{**valid_record, "Contract": "  Two year "}).Contract == "Two year"


def test_batch_limits(valid_record):
    with pytest.raises(ValidationError):
        BatchRequest(instances=[])
    with pytest.raises(ValidationError):
        BatchRequest(instances=[valid_record] * (MAX_BATCH + 1))
    assert len(BatchRequest(instances=[valid_record] * 3).instances) == 3
