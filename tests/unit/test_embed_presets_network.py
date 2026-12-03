"""Checks the preset table against the models' own small config files on the Hugging Face Hub.

Marked ``network``: no weights are downloaded, only a few KB of JSON per model.
"""

from __future__ import annotations

import json

import pytest

from ragkit.embed.presets import PRESETS


@pytest.mark.network
@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_matches_the_published_model_files(name: str) -> None:
    from huggingface_hub import hf_hub_download

    preset = PRESETS[name]

    def read(file: str) -> dict[str, object]:
        with open(hf_hub_download(preset.model, file), encoding="utf-8") as handle:
            data: dict[str, object] = json.load(handle)
            return data

    assert read("1_Pooling/config.json")["word_embedding_dimension"] == preset.dim
    assert read("sentence_bert_config.json")["max_seq_length"] == preset.max_seq_length
    has_custom_code = bool(read("config.json").get("auto_map"))
    assert has_custom_code == preset.requires_remote_code
