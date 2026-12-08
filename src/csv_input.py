"""Strict, bounded CSV parser for the classification lab."""

import csv
from io import StringIO

import pandas as pd


def read_csv(content: bytes) -> pd.DataFrame:
    if not isinstance(content, bytes) or not content or len(content) > 2 * 1024 * 1024:
        raise ValueError("CSV must be nonempty and at most 2 MiB.")
    try:
        reader = csv.reader(
            StringIO(content.decode("utf-8-sig"), newline=""), strict=True
        )
        header = next(reader)
        if (
            not 2 <= len(header) <= 51
            or len(header) != len(set(header))
            or any(not x.strip() for x in header)
        ):
            raise ValueError("Invalid CSV columns.")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError("Invalid CSV row length.")
            rows.append(row)
            if len(rows) > 2000:
                raise ValueError("Too many rows.")
        return pd.DataFrame(rows, columns=header).replace("", float("nan"))
    except (UnicodeError, csv.Error, StopIteration) as exc:
        raise ValueError("Invalid UTF-8 CSV.") from exc
