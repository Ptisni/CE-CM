import io
import json
import zipfile

import pytest

from utils.download_artifact import (
    install_artifact,
    resolve_hf_dataset_zip,
    safe_extract_zip,
)


def write_zip(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)


def test_install_artifact_accepts_archive_with_target_root(tmp_path):
    archive_path = tmp_path / "trajectories.zip"
    write_zip(
        archive_path,
        {
            "macro_trajectories/human_macro_trajectory_dataset.npy": "dataset",
            "macro_trajectories/0001/trajectory.npy": "trajectory",
        },
    )
    target = tmp_path / "macro_trajectories"

    installed = install_artifact(
        str(archive_path),
        target,
        required_paths=["human_macro_trajectory_dataset.npy"],
    )

    assert installed == target.resolve()
    assert (target / "human_macro_trajectory_dataset.npy").read_text() == "dataset"
    assert (target / "0001" / "trajectory.npy").read_text() == "trajectory"


def test_install_artifact_accepts_archive_with_wrapper_folder(tmp_path):
    archive_path = tmp_path / "precompute.zip"
    write_zip(
        archive_path,
        {
            "paper-artifacts/exp_policies/level.npy": "policy",
            "paper-artifacts/rollouts/level.npy": "rollout",
        },
    )
    target = tmp_path / "precompute"

    install_artifact(
        str(archive_path),
        target,
        required_paths=["exp_policies", "rollouts"],
    )

    assert (target / "exp_policies" / "level.npy").read_text() == "policy"
    assert (target / "rollouts" / "level.npy").read_text() == "rollout"


def test_install_artifact_refuses_nonempty_target_without_overwrite(tmp_path):
    archive_path = tmp_path / "artifact.zip"
    write_zip(archive_path, {"file.txt": "new"})
    target = tmp_path / "target"
    target.mkdir()
    (target / "existing.txt").write_text("existing")

    with pytest.raises(FileExistsError, match="already has content"):
        install_artifact(str(archive_path), target)


def test_install_artifact_reports_missing_required_path(tmp_path):
    archive_path = tmp_path / "artifact.zip"
    write_zip(archive_path, {"file.txt": "new"})

    with pytest.raises(FileNotFoundError, match="required path"):
        install_artifact(str(archive_path), tmp_path / "target", required_paths=["missing"])


def test_safe_extract_zip_rejects_path_traversal(tmp_path):
    archive_path = tmp_path / "bad.zip"
    write_zip(archive_path, {"../evil.txt": "bad"})

    with pytest.raises(ValueError, match="Unsafe archive path"):
        safe_extract_zip(archive_path, tmp_path / "target")


def test_resolve_hf_dataset_zip_builds_direct_download_url(monkeypatch):
    payload = {
        "siblings": [
            {"rfilename": "README.md"},
            {"rfilename": "artifacts/precompute data.zip"},
        ]
    }

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    def fake_urlopen(url):
        assert url == "https://huggingface.co/api/datasets/Ptisni/repo/revision/main"
        return FakeResponse(json.dumps(payload).encode())

    monkeypatch.setattr("utils.download_artifact.urllib.request.urlopen", fake_urlopen)

    assert resolve_hf_dataset_zip("Ptisni/repo") == (
        "https://huggingface.co/datasets/Ptisni/repo/resolve/main/"
        "artifacts/precompute%20data.zip"
    )


def test_resolve_hf_dataset_zip_requires_exactly_one_zip(monkeypatch):
    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setattr(
        "utils.download_artifact.urllib.request.urlopen",
        lambda url: FakeResponse(json.dumps({"siblings": []}).encode()),
    )

    with pytest.raises(FileNotFoundError, match="No ZIP artifact"):
        resolve_hf_dataset_zip("Ptisni/repo")
