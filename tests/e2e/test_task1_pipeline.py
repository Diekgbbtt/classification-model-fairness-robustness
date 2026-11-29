"""End-to-end Task 1 pipeline tests on real corpus specs.

Primary seam: task1 in main.py. Real specification in, verdict boolean out.
Asserts agreement with the corpus reference labels.
"""

import glob

import pytest

from project_code.main import task1
from project_code.utils.task_parsing import parse_testcase


def test_task1_verifies_fast_true_gelu_spec():
    spec = parse_testcase("test_cases/task1/task1_14.toml")
    assert spec.general_info.verified is True
    assert task1(spec) is True


def test_task1_witnesses_fast_false_gelu_spec():
    spec = parse_testcase("test_cases/task1/task1_11.toml")
    assert spec.general_info.verified is False
    assert task1(spec) is False


def test_task1_matches_reference_on_two_layer_gelu_specs():
    """GELU specs including the hard two layer case task1_16."""
    for name, want in (("task1_2", True), ("task1_13", True), ("task1_16", False)):
        spec = parse_testcase(f"test_cases/task1/{name}.toml")
        assert task1(spec) is want, name


@pytest.mark.slow
def test_task1_matches_reference_on_full_task1_corpus():
    """All 21 task1 specs. Slow: runs the whole corpus."""
    for path in sorted(glob.glob("test_cases/task1/*.toml")):
        spec = parse_testcase(path)
        assert task1(spec) is spec.general_info.verified, path
