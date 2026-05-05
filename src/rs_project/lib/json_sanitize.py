from __future__ import annotations

import math

import numpy as np
import pandas as pd


def clean_json_value(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, dict)):
        return value
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, np.generic):
        return clean_json_value(value.item())
    if pd.isna(value):
        return None
    return value


def clean_record(record: dict) -> dict:
    return {key: clean_json_value(value) for key, value in record.items()}


def clean_records(records: list[dict]) -> list[dict]:
    return [clean_record(record) for record in records]
