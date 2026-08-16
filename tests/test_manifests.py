from __future__ import annotations

from hbcnet.manifests import ArtifactRecord, sha256_file


def test_artifact_record_hashes_real_file(repository_root) -> None:
    path = repository_root / "configs/totalseg117/decode.yaml"
    record = ArtifactRecord.from_path("decode_config", path, relative_to=repository_root)
    assert record.path == "configs/totalseg117/decode.yaml"
    assert record.sha256 == sha256_file(path)
    assert record.bytes == path.stat().st_size
