"""autotherm tests."""

import autotherm


def test_stub() -> None:
    """Stub test to ensure the test suite runs."""
    print(autotherm.__version__)  # noqa: T201


def test__greet() -> None:
    """Test the greet function."""
    assert autotherm.greet("World") == "Hello, World!"


def test__greet_jim() -> None:
    """Test the greet_jim function."""
    assert autotherm.greet_jim() == "Hello, Jim!"
