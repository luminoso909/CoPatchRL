"""Content-bound adapter provenance shared with frozen evaluation, without torch."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from copatch_rl.contracts import ContractModel, NonEmpty

SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class BaseIdentity(ContractModel):
    model_id: NonEmpty
    revision: NonEmpty
    sha256: SHA256
    lora: SHA256


class AdapterLineage(ContractModel):
    schema_version: Literal[1] = 1
    stage: Literal["sft", "grpo"]
    base_identity: BaseIdentity
    checkpoint_sha256: SHA256
    completed_steps: Annotated[int, Field(strict=True, ge=0)]
    adapter_weights_sha256: SHA256
    adapter_config_sha256: SHA256
    source_sft_adapter_sha256: SHA256 | None = None
    source_sft_checkpoint_sha256: SHA256 | None = None

    @model_validator(mode="after")
    def check_source(self) -> Self:
        sources = (self.source_sft_adapter_sha256, self.source_sft_checkpoint_sha256)
        if (self.stage == "sft" and any(item is not None for item in sources)) or (
            self.stage == "grpo" and any(item is None for item in sources)
        ):
            raise ValueError("only GRPO adapters require a verified SFT source")
        return self


def file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("adapter lineage requires regular local files")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_lineage(adapter_path: Path) -> AdapterLineage:
    """Verify the exported tensors/config against their immutable sidecar.

    The full adapter-directory hash includes this sidecar; the sidecar never
    includes its own directory hash, avoiding a circular content identity.
    """
    root = Path(adapter_path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("adapter lineage requires a regular local directory")
    path = root / "copatch_lineage.json"
    file_sha256(path)
    lineage = AdapterLineage.model_validate_json(path.read_bytes())
    if (
        file_sha256(root / "adapter_model.safetensors") != lineage.adapter_weights_sha256
        or file_sha256(root / "adapter_config.json") != lineage.adapter_config_sha256
    ):
        raise ValueError("adapter contents differ from their lineage record")
    return lineage
