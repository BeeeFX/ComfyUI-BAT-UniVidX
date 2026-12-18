"""Weights in a folder registered through extra_model_paths.yaml are found
without downloading. Needs COMFYUI_PATH (see conftest).

Studio installs keep every model on a shared folder registered that way;
ComfyUI's own models/ (``folder_paths.models_dir``) stays empty. The loader
used to search only models_dir, so it downloaded Wan2.1-T2V-14B (~57 GB) into
the ComfyUI install even though the weights were already on the share.
"""
from __future__ import annotations

import sys

import pytest

from conftest import requires_comfyui

pytestmark = requires_comfyui


@pytest.fixture
def studio_layout(pack, tmp_path, monkeypatch):
    import folder_paths

    nodes = sys.modules[pack.__name__ + ".unividx_nodes"]
    ad = sys.modules[pack.__name__ + ".unividx_wrapper_runtime.auto_download"]

    own = tmp_path / "comfyui_models"          # ComfyUI's own models/: empty
    own.mkdir()
    shared = tmp_path / "studio" / "unividx"    # the registered share
    wan = shared / "Wan2.1-T2V-14B"
    wan.mkdir(parents=True)
    (wan / "models_t5_umt5-xxl-enc-bf16.pth").touch()
    (wan / "Wan2.1_VAE.pth").touch()
    for variant in ("intrinsic", "alpha"):
        (shared / f"univid_{variant}.safetensors").touch()

    monkeypatch.setattr(folder_paths, "models_dir", str(own))
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "unividx", ([str(shared)], set()))
    monkeypatch.setattr(nodes, "_WAN_PATH_CACHE", None)

    def no_download(*_a, **_k):
        raise AssertionError("tried to download although the weights are registered")

    monkeypatch.setattr(ad, "_download_wan21", no_download)
    monkeypatch.setattr(ad, "_download_unividx_ckpt", no_download)
    return nodes, wan, shared


def test_registered_folders_are_listed(studio_layout):
    nodes, _wan, shared = studio_layout
    assert str(shared) in nodes._registered_model_dirs("unividx", "no_such_key")


def test_dropdown_scan_sees_the_share(studio_layout):
    nodes, wan, _shared = studio_layout
    assert str(wan) in nodes._list_known_wan_paths()


@pytest.mark.parametrize("variant", ["intrinsic", "alpha"])
def test_auto_resolves_from_the_share_without_download(studio_layout, variant):
    nodes, wan, shared = studio_layout
    wan21_path, ckpt_path = nodes._resolve_weights("auto", variant)
    assert wan21_path == str(wan)
    assert ckpt_path == str(shared / f"univid_{variant}.safetensors")
