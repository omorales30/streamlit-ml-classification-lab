import pytest

from src.csv_input import read_csv


def test_valid_csv():
    frame = read_csv(b"feature,target\n1,yes\n2,no\n")
    assert frame.shape == (2, 2)
    assert list(frame.columns) == ["feature", "target"]


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"\xff",
        b"x,x\n1,2",
        b"x,y\n1,2,3",
        b'x,y\n"unterminated,2',
        b"x" * (2 * 1024 * 1024 + 1),
    ],
    ids=["empty", "encoding", "duplicate", "columns", "quotes", "oversize"],
)
def test_rejects_malformed_csv(payload):
    with pytest.raises(ValueError):
        read_csv(payload)
