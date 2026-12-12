"""Resolve the pinned M4 model release for hosted inference."""

from hashlib import file_digest
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from mravplus_infer import BUNDLE_FILENAME, STAGE2_FILENAME, ModelFilesMissing, find_model_file

MODEL_REPO = "mravplus-team/mravplus-models"
MODEL_REVISION = "75d22a4ec53e7df3f903f5fac41ae25e7b0dcd24"
MODEL_SHA256 = {
    BUNDLE_FILENAME: "2edf5720f93d9e77e1f83a18b6e4c42a8144f85e9e5cc665532954eaba3cc2a6",
    STAGE2_FILENAME: "3056afbafbe40691506a94a654266e810f2602c81392e51512a1701c03b97441",
}


def resolve_deployment_models(token: str | None) -> dict[str, Path]:
    """Resolve and verify both artifacts before either is deserialized."""
    paths = {}
    for filename, expected_hash in MODEL_SHA256.items():
        path = find_model_file(filename)
        if path is None:
            if not token:
                raise ModelFilesMissing(
                    f"{filename} is missing. Add both model files locally or configure HF_TOKEN."
                )
            try:
                path = Path(hf_hub_download(
                    repo_id=MODEL_REPO, filename=filename, revision=MODEL_REVISION, token=token,
                ))
            except (HfHubHTTPError, OSError) as err:
                raise ModelFilesMissing(
                    f"Could not fetch {filename}. Check that HF_TOKEN can read the pinned model release."
                ) from err

        with path.open("rb") as model_file:
            actual_hash = file_digest(model_file, "sha256").hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {filename}. Use the verified M4 model release.")
        paths[filename] = path
    return paths
