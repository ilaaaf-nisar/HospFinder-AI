
import re
import unicodedata


UNKNOWN_VALUES = {
    "",
    "unknown",
    "n/a",
    "na",
    "not available",
    "not specified",
    "null",
}


def normalize_text(value: str) -> str:

    value = unicodedata.normalize(
        "NFKC",
        value,
    )

    value = value.casefold()

    value = re.sub(
        r"[\W_]+",
        " ",
        value,
        flags=re.UNICODE,
    )

    return " ".join(value.split())


def normalize_hospital_name(
    hospital_name: str,
) -> str:

    if not isinstance(hospital_name, str):

        raise ValueError(
            "Hospital name must be a string."
        )

    normalized = normalize_text(
        hospital_name
    )

    if not normalized:

        raise ValueError(
            "Hospital name cannot be empty."
        )

    return normalized


def is_missing(value) -> bool:

    if value is None:
        return True

    if isinstance(value, str):

        return (
            value.strip().casefold()
            in UNKNOWN_VALUES
        )

    return False
