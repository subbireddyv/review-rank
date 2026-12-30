import zipfile

import pytest

from get_model import checksum, verify_and_unpack


def test_only_the_expected_package_is_unpacked(tmp_path):
    package = tmp_path / "demo-model.zip"
    with zipfile.ZipFile(package, "w") as packed:
        packed.writestr("settings.json", "{}")
    with pytest.raises(SystemExit, match="checksum"):
        verify_and_unpack(package, "0" * 64, tmp_path / "model")
    assert not (tmp_path / "model").exists()
    verify_and_unpack(package, checksum(package), tmp_path / "model")
    assert (tmp_path / "model" / "settings.json").read_text() == "{}"
