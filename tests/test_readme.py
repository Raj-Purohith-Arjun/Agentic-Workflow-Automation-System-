"""The README must not claim what the code does not do."""

from pathlib import Path

README = (Path(__file__).resolve().parent.parent / "README.md").read_text()


def test_no_unsupported_claims():
    lowered = README.lower()
    for claim in ("55%", "production-grade", "production-ready"):
        assert claim not in lowered


def test_says_what_is_fixed_and_simulated():
    assert "fixed plans, sample data and simulated services" in README
    assert "AI planner needs an OpenAI API key" in README
