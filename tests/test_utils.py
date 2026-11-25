"""Tests for reproducibility utilities."""

import json
import platform

from src.utils.reproducibility import record_environment, set_seed


class TestSetSeed:
    """Tests for set_seed function."""

    def test_set_seed_does_not_raise(self):
        """set_seed should run without error."""
        set_seed(42)

    def test_set_seed_different_values(self):
        """set_seed should accept different seed values."""
        set_seed(0)
        set_seed(123)
        set_seed(999999)

    def test_set_seed_produces_deterministic_numpy(self):
        """Same seed should produce same numpy random values."""
        import numpy as np

        set_seed(42)
        a = np.random.rand(5)

        set_seed(42)
        b = np.random.rand(5)

        assert (a == b).all()

    def test_set_seed_produces_deterministic_random(self):
        """Same seed should produce same stdlib random values."""
        import random

        set_seed(42)
        a = [random.random() for _ in range(5)]

        set_seed(42)
        b = [random.random() for _ in range(5)]

        assert a == b


class TestRecordEnvironment:
    """Tests for record_environment function."""

    def test_returns_dict(self):
        """record_environment should return a dictionary."""
        result = record_environment()
        assert isinstance(result, dict)

    def test_has_required_keys(self):
        """Result should contain all expected top-level keys."""
        result = record_environment()
        expected_keys = {"timestamp", "python", "platform", "git", "compute", "packages"}
        assert expected_keys.issubset(result.keys())

    def test_platform_info_valid(self):
        """Platform info should match actual system."""
        result = record_environment()
        assert result["platform"]["system"] == platform.system()
        assert result["platform"]["machine"] == platform.machine()

    def test_python_version_present(self):
        """Python version should be a non-empty string."""
        result = record_environment()
        assert len(result["python"]["version"]) > 0

    def test_packages_is_dict(self):
        """Packages should be a dict of package names to versions."""
        result = record_environment()
        assert isinstance(result["packages"], dict)
        assert "numpy" in result["packages"]

    def test_git_commit_is_string(self):
        """Git commit should be a string (SHA or 'unknown')."""
        result = record_environment()
        assert isinstance(result["git"]["commit"], str)

    def test_compute_has_device(self):
        """Compute info should include a device field."""
        result = record_environment()
        assert "device" in result["compute"]

    def test_saves_to_file(self, tmp_path):
        """record_environment should save JSON when output_path given."""
        output_file = tmp_path / "env_record.json"
        result = record_environment(output_path=str(output_file))

        assert output_file.exists()
        with open(output_file) as f:
            saved = json.load(f)
        assert saved == result

    def test_creates_parent_directories(self, tmp_path):
        """Should create parent dirs if they don't exist."""
        output_file = tmp_path / "nested" / "dir" / "env.json"
        record_environment(output_path=str(output_file))
        assert output_file.exists()
