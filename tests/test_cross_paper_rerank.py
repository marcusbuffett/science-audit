"""Tests for continuous cross-paper index emission, Forensic-DINOv2 reranking, and incremental shard sweeps."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from psycopg.rows import dict_row

from scripts import ensure_spot_scanners as keeper
from scripts import sweep_panel_index_gcs as sweep
from scripts.lib.sweep_helpers import BLOT_DCT_DIM, EMBED_DIM

ROOT = Path(__file__).resolve().parents[1]
LAUNCH_SCRIPT = ROOT / "infra/launch_spot_scanner.sh"


class _FakeOrtSession:
    """Lightweight deterministic ONNX Runtime stand-in returning 512-D vectors."""

    def __init__(self, embed_fn):
        self._embed_fn = embed_fn
        self.calls = 0
        self.last_input: np.ndarray | None = None

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding")]

    def run(self, output_names, feed_dict):
        assert output_names == ["embedding"]
        tensor = feed_dict["input"]
        self.last_input = tensor
        self.calls += 1
        vec = np.asarray(self._embed_fn(tensor), dtype=np.float32).reshape(1, -1)
        return [vec]


def _solid_bgr(b: int, g: int, r: int, h: int = 96, w: int = 128) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = b
    img[:, :, 1] = g
    img[:, :, 2] = r
    return img


def _make_vec_i8(seed: int, *, unit_vec: np.ndarray | None = None) -> list[int]:
    if unit_vec is None:
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(EMBED_DIM).astype(np.float32)
        v /= np.linalg.norm(v)
    else:
        v = unit_vec.astype(np.float32)
        v /= np.linalg.norm(v)
    q = np.clip(np.round(v * 127.0), -127, 127).astype(np.int8)
    return q.tolist()


def _unique_surname(paper_id: str) -> str:
    letters = "".join(chr(ord("a") + (ord(ch) % 26)) for ch in paper_id)
    return f"Sur{letters}z"


def _write_panel_shard(
    path: Path,
    rows: list[dict],
    *,
    embedder_version: str = "sscd_disc_mixup",
) -> None:
    schema = pa.schema(
        [
            ("paper_id", pa.string()),
            ("doi", pa.string()),
            ("journal", pa.string()),
            ("year", pa.int32()),
            ("title_norm", pa.string()),
            ("authors_json", pa.string()),
            ("figure", pa.string()),
            ("x", pa.int32()),
            ("y", pa.int32()),
            ("w", pa.int32()),
            ("h", pa.int32()),
            ("modality", pa.string()),
            ("channel", pa.string()),
            ("entropy", pa.float32()),
            ("sha256", pa.string()),
            ("phash64", pa.uint64()),
            ("dhash64", pa.uint64()),
            ("vec_i8", pa.list_(pa.int8(), EMBED_DIM)),
            ("blot_dct_i8", pa.list_(pa.int8(), BLOT_DCT_DIM)),
        ],
        metadata={b"embedder_version": embedder_version.encode("utf-8")},
    )
    cols = {field.name: [] for field in schema}
    for idx, row in enumerate(rows):
        cols["paper_id"].append(row["paper_id"])
        cols["doi"].append(row.get("doi", f"10.1000/{row['paper_id']}"))
        cols["journal"].append(row.get("journal", "Nature"))
        cols["year"].append(row.get("year", 2024))
        cols["title_norm"].append(row.get("title_norm", f"study {row['paper_id']}"))
        cols["authors_json"].append(json.dumps(row.get("authors", [_unique_surname(row["paper_id"])])))
        cols["figure"].append(row.get("figure", f"fig{idx + 1}.jpg"))
        cols["x"].append(row.get("x", 10))
        cols["y"].append(row.get("y", 20))
        cols["w"].append(row.get("w", 128))
        cols["h"].append(row.get("h", 128))
        cols["modality"].append(row.get("modality", "microscopy"))
        cols["channel"].append(row.get("channel", "RGB"))
        cols["entropy"].append(float(row.get("entropy", 5.2)))
        cols["sha256"].append(row.get("sha256", f"{row['paper_id']}_{idx:056x}"[:64]))
        cols["phash64"].append(int(row.get("phash64", (idx + 1) * 0x123456789ABCDEF)))
        cols["dhash64"].append(int(row.get("dhash64", (idx + 1) * 0x123456789ABCDEF)))
        cols["vec_i8"].append(row["vec_i8"])
        cols["blot_dct_i8"].append(row.get("blot_dct_i8"))
    table = pa.table(cols, schema=schema)
    pq.write_table(table, path)


def test_dino_preprocessing_exact_bicubic_rgb_imagenet_and_inputs(tmp_path: Path) -> None:
    bgr = np.zeros((64, 96, 3), dtype=np.uint8)
    bgr[:, :, 0] = 30   # B
    bgr[:, :, 1] = 120  # G
    bgr[:, :, 2] = 210  # R
    bgr[10:30, 20:50, 2] = 250

    tensor = sweep.preprocess_panel_for_dino(bgr)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]

    # Verify exact match with cv.cvtColor(BGR2RGB) + INTER_CUBIC + ImageNet mean/std
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    resized = cv.resize(rgb, (224, 224), interpolation=cv.INTER_CUBIC).astype(np.float32) / 255.0
    expected = ((resized - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)).transpose(2, 0, 1)[None, ...]
    np.testing.assert_allclose(tensor, expected, atol=1e-6)

    # Encoded PNG bytes and on-disk Path produce identical tensors
    ok, png = cv.imencode(".png", bgr)
    assert ok
    png_bytes = png.tobytes()
    np.testing.assert_allclose(sweep.preprocess_panel_for_dino(png_bytes), expected, atol=1e-6)

    img_path = tmp_path / "panel.png"
    img_path.write_bytes(png_bytes)
    np.testing.assert_allclose(sweep.preprocess_panel_for_dino(img_path), expected, atol=1e-6)

    # Grayscale and BGRA are converted cleanly to 3-channel RGB
    gray = np.full((50, 60), 128, dtype=np.uint8)
    assert sweep.preprocess_panel_for_dino(gray).shape == (1, 3, 224, 224)
    bgra = np.full((50, 60, 4), 200, dtype=np.uint8)
    assert sweep.preprocess_panel_for_dino(bgra).shape == (1, 3, 224, 224)


def test_dino_reranker_l2_cosine_filtering_evidence_and_fused_sort() -> None:
    # Map mean normalized RGB channel triplet to distinct 512-D embeddings (unnormalized to verify L2 norm)
    def fake_embed(tensor: np.ndarray) -> np.ndarray:
        r_mean = float(tensor[0, 0].mean())
        g_mean = float(tensor[0, 1].mean())
        b_mean = float(tensor[0, 2].mean())
        vec = np.zeros(512, dtype=np.float32)
        if r_mean > 1.5 and g_mean < -1.0:
            # Reddish panel
            vec[0] = 3.0
        elif g_mean > 1.5 and r_mean < -1.0:
            # Greenish panel (orthogonal to red -> dino_cos = 0.0)
            vec[1] = 4.0
        elif b_mean > 1.5 and r_mean < -1.0:
            # Bluish panel
            vec[2] = 5.0
        elif r_mean > 0.5 and b_mean > 0.5:
            # Purple panel: cosine ~0.7071 with blue, ~0.7071 with red
            vec[0] = 2.0
            vec[2] = 2.0
        else:
            # Near-identical to blue: cosine ~0.995 with blue
            vec[2] = 10.0
            vec[3] = 1.0
        return vec

    session = _FakeOrtSession(fake_embed)
    reranker = sweep.ForensicDinoReranker(session=session)

    red = _solid_bgr(10, 10, 245)
    green = _solid_bgr(10, 245, 10)
    blue = _solid_bgr(245, 10, 10)
    purple = _solid_bgr(210, 20, 210)
    blue_near = _solid_bgr(150, 150, 150)

    emb = reranker.embed(blue)
    assert emb.shape == (512,)
    assert pytest.approx(float(np.linalg.norm(emb)), abs=1e-5) == 1.0
    assert pytest.approx(reranker.score_pair(red, green), abs=1e-5) == 0.0
    assert reranker.score_pair(blue, blue_near) > 0.99

    session.calls = 0
    candidates = [
        {
            "paper_a": "PMC1",
            "paper_b": "PMC2",
            "figure_a": "f1.png",
            "figure_b": "f2.png",
            "box_a": [0, 0, 128, 96],
            "box_b": [0, 0, 128, 96],
            "channel_a": "RGB",
            "channel_b": "RGB",
            "via": "sscd_cos",
            "score": 0.96,  # High SSCD false positive, but orthogonal in DINO -> filtered!
        },
        {
            "paper_a": "PMC3",
            "paper_b": "PMC4",
            "figure_a": "f3.png",
            "figure_b": "f4.png",
            "box_a": [0, 0, 128, 96],
            "box_b": [0, 0, 128, 96],
            "channel_a": "RGB",
            "channel_b": "RGB",
            "via": "sscd_cos",
            "score": 0.92,  # Moderate DINO (~0.7071) -> fused ~0.8136
            "evidence_json": {"existing_key": "keep_me"},
        },
        {
            "paper_a": "PMC5",
            "paper_b": "PMC6",
            "figure_a": "f5.png",
            "figure_b": "f6.png",
            "box_a": [0, 0, 128, 96],
            "box_b": [0, 0, 128, 96],
            "channel_a": "RGB",
            "channel_b": "RGB",
            "via": "sscd_cos",
            "score": 0.84,  # Lower SSCD, but very high DINO (~0.995) -> fused ~0.9175 (must rank #1!)
        },
        {
            "paper_a": "PMC7",
            "paper_b": "PMC8",
            "figure_a": "f7.png",
            "figure_b": "f8.png",
            "box_a": [0, 0, 128, 96],
            "box_b": [0, 0, 128, 96],
            "channel_a": "RGB",
            "channel_b": "RGB",
            "via": "sscd_cos",
            "score": 0.90,  # Missing crop -> preserved after reranked pairs
        },
    ]

    crops = {
        ("PMC1", "f1.png"): red,
        ("PMC2", "f2.png"): green,
        ("PMC3", "f3.png"): blue,
        ("PMC4", "f4.png"): purple,
        ("PMC5", "f5.png"): blue,
        ("PMC6", "f6.png"): blue_near,
        ("PMC7", "f7.png"): None,
        ("PMC8", "f8.png"): blue,
    }

    def resolver(cand: dict, side: str):
        return crops.get((cand[f"paper_{side}"], cand[f"figure_{side}"]))

    out = reranker.rerank_candidates(candidates, crop_resolver=resolver, min_cos=0.65, top_k=10)
    assert [f"{c['paper_a']}:{c['paper_b']}" for c in out] == ["PMC5:PMC6", "PMC3:PMC4", "PMC7:PMC8"]

    top = out[0]
    assert top["sscd_cos"] == 0.84
    assert top["dino_cos"] == pytest.approx(10.0 / np.sqrt(101.0), abs=1e-4)
    assert top["fused_cos"] == pytest.approx(0.5 * 0.84 + 0.5 * top["dino_cos"], abs=1e-4)

    second = out[1]
    assert second["sscd_cos"] == 0.92
    assert second["dino_cos"] == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-4)
    assert second["fused_cos"] == pytest.approx(0.5 * 0.92 + 0.5 * second["dino_cos"], abs=1e-4)
    assert second["evidence_json"]["existing_key"] == "keep_me"
    assert second["evidence_json"]["dino_cos"] == second["dino_cos"]
    assert second["evidence_json"]["fused_cos"] == second["fused_cos"]

    missing = out[2]
    assert missing["dino_cos"] is None
    assert missing["fused_cos"] is None

    # Verify top_k truncation works before ONNX inference
    session.calls = 0
    truncated = reranker.rerank_candidates(candidates, crop_resolver=resolver, min_cos=0.65, top_k=1)
    assert truncated == []  # Only PMC1:PMC2 (highest SSCD=0.96) was considered and filtered by DINO
    assert session.calls == 2


def test_resolve_rerank_onnx_path_caches_gcs_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, *, check=False):
        calls.append(list(cmd))
        dest = Path(cmd[-1])
        dest.write_bytes(b"fake-onnx-model")
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(sweep.subprocess, "run", fake_run)
    uri = "gs://mbuffett-science-audit-corpus/models/forensic_embed_v1/forensic_dinov2_small_fp32.onnx"
    p1 = sweep.resolve_rerank_onnx_path(uri, cache_dir=tmp_path)
    assert p1 == tmp_path / "forensic_dinov2_small_fp32.onnx"
    assert p1.read_bytes() == b"fake-onnx-model"
    assert len(calls) == 1
    assert calls[0][:3] == ["gcloud", "storage", "cp"]

    # Second resolution hits local cache without re-running gcloud
    p2 = sweep.resolve_rerank_onnx_path(uri, cache_dir=tmp_path)
    assert p2 == p1
    assert len(calls) == 1


def test_incremental_shard_watermark_queries_only_new_against_full_history(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    state_file = tmp_path / "panel_sweep_state.json"

    rng = np.random.default_rng(42)
    vec_ab = rng.standard_normal(EMBED_DIM).astype(np.float32)
    vec_ab /= np.linalg.norm(vec_ab)
    vec_ac = rng.standard_normal(EMBED_DIM).astype(np.float32)
    vec_ac /= np.linalg.norm(vec_ac)
    vec_noise = rng.standard_normal(EMBED_DIM).astype(np.float32)
    vec_noise /= np.linalg.norm(vec_noise)

    # Historical shard 1: PMC1 has two panels (one matching PMC2, one matching future PMC3)
    _write_panel_shard(
        shards_dir / "shard_001.parquet",
        [
            {"paper_id": "PMC1", "figure": "fig1a.png", "vec_i8": _make_vec_i8(1, unit_vec=vec_ab), "sha256": "a" * 64, "phash64": 0x1111000011110001, "dhash64": 0x1111000011110001},
            {"paper_id": "PMC1", "figure": "fig1b.png", "vec_i8": _make_vec_i8(2, unit_vec=vec_ac), "sha256": "b" * 64, "phash64": 0x2222000022220002, "dhash64": 0x2222000022220002},
        ],
    )
    # Historical shard 2: PMC2 matches PMC1:fig1a
    _write_panel_shard(
        shards_dir / "shard_002.parquet",
        [
            {"paper_id": "PMC2", "figure": "fig2a.png", "vec_i8": _make_vec_i8(3, unit_vec=vec_ab), "sha256": "c" * 64, "phash64": 0x3333000033330003, "dhash64": 0x3333000033330003},
            {"paper_id": "PMC9", "figure": "fig9a.png", "vec_i8": _make_vec_i8(4, unit_vec=vec_noise), "sha256": "d" * 64, "phash64": 0x4444000044440004, "dhash64": 0x4444000044440004},
        ],
    )

    # Run 1: both shards are new -> detects PMC1 <-> PMC2 and records watermark
    hits1 = sweep.find_candidates(
        shards_dir,
        modes="hashes,sscd",
        min_cosine=0.90,
        state_file=state_file,
        only_new_shards=True,
    )
    assert [(h["paper_a"], h["paper_b"]) for h in hits1] == [("PMC1", "PMC2")]
    assert sweep.load_shard_watermark(state_file) == {"shard_001.parquet", "shard_002.parquet"}

    # Run 2: no new shards -> returns immediately with 0 hits
    hits2 = sweep.find_candidates(
        shards_dir,
        modes="hashes,sscd",
        min_cosine=0.90,
        state_file=state_file,
        only_new_shards=True,
    )
    assert hits2 == []

    # Run 3: shard_003 arrives with PMC3 matching historical PMC1:fig1b (via SSCD)
    # Must detect (PMC1, PMC3) without re-emitting historical (PMC1, PMC2)!
    _write_panel_shard(
        shards_dir / "shard_003.parquet",
        [
            {"paper_id": "PMC3", "figure": "fig3a.png", "vec_i8": _make_vec_i8(5, unit_vec=vec_ac), "sha256": "e" * 64, "phash64": 0x5555000055550005, "dhash64": 0x5555000055550005},
        ],
    )
    hits3 = sweep.find_candidates(
        shards_dir,
        modes="hashes,sscd",
        min_cosine=0.90,
        state_file=state_file,
        only_new_shards=True,
    )
    assert [(h["paper_a"], h["paper_b"]) for h in hits3] == [("PMC1", "PMC3")]
    assert hits3[0]["via"] == "sscd_cos"
    assert sweep.load_shard_watermark(state_file) == {
        "shard_001.parquet",
        "shard_002.parquet",
        "shard_003.parquet",
    }

    # Run 4: shard_004 arrives with exact SHA256 match against historical PMC1:fig1a
    _write_panel_shard(
        shards_dir / "shard_004.parquet",
        [
            {"paper_id": "PMC4", "figure": "fig4a.png", "vec_i8": _make_vec_i8(99), "sha256": "a" * 64, "phash64": 0x6666000066660006, "dhash64": 0x6666000066660006},
        ],
    )
    hits4 = sweep.find_candidates(
        shards_dir,
        modes="hashes,sscd",
        min_cosine=0.90,
        state_file=state_file,
        only_new_shards=True,
    )
    assert [(h["paper_a"], h["paper_b"]) for h in hits4] == [("PMC1", "PMC4")]
    assert hits4[0]["via"] == "exact_sha256"


def test_incremental_ann_preserves_historical_hub_veto(tmp_path: Path) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    state_file = tmp_path / "hub_state.json"

    rng = np.random.default_rng(7)
    hub_vec = rng.standard_normal(EMBED_DIM).astype(np.float32)
    hub_vec /= np.linalg.norm(hub_vec)
    q_hub = _make_vec_i8(1, unit_vec=hub_vec)

    real_vec = rng.standard_normal(EMBED_DIM).astype(np.float32)
    real_vec /= np.linalg.norm(real_vec)
    q_real = _make_vec_i8(2, unit_vec=real_vec)

    # 9 distinct historical papers all share the same boilerplate vector -> high-degree hub (degree >= 8)
    # Plus 1 legitimate historical panel (PMC200) matching new PMC888
    _write_panel_shard(
        shards_dir / "hist.parquet",
        [
            {"paper_id": f"PMC10{i}", "figure": "logo.png", "vec_i8": q_hub, "sha256": f"{i:064x}", "phash64": 1000 + i * 100, "dhash64": 2000 + i * 100}
            for i in range(9)
        ]
        + [
            {"paper_id": "PMC200", "figure": "real.png", "vec_i8": q_real, "sha256": "e" * 64, "phash64": 555555, "dhash64": 666666},
        ],
    )
    sweep.save_shard_watermark(state_file, {"hist.parquet"})

    # New shard has 1 paper matching the boilerplate hub (must be vetoed) and 1 matching PMC200 (must survive)
    _write_panel_shard(
        shards_dir / "new.parquet",
        [
            {"paper_id": "PMC999", "figure": "logo.png", "vec_i8": q_hub, "sha256": "f" * 64, "phash64": 999999, "dhash64": 888888},
            {"paper_id": "PMC888", "figure": "copy.png", "vec_i8": q_real, "sha256": "d" * 64, "phash64": 777777, "dhash64": 444444},
        ],
    )
    hits = sweep.find_candidates(
        shards_dir,
        modes="sscd",
        min_cosine=0.90,
        state_file=state_file,
        only_new_shards=True,
    )
    assert [(h["paper_a"], h["paper_b"]) for h in hits] == [("PMC200", "PMC888")]


def test_sweep_main_dry_run_does_not_advance_watermark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    state_file = tmp_path / "state.json"
    out_file = tmp_path / "out.jsonl"

    rng = np.random.default_rng(11)
    vec = rng.standard_normal(EMBED_DIM).astype(np.float32)
    vec /= np.linalg.norm(vec)
    q = _make_vec_i8(1, unit_vec=vec)
    _write_panel_shard(
        shards_dir / "s1.parquet",
        [
            {"paper_id": "PMC10", "figure": "f1.png", "vec_i8": q, "sha256": "1" * 64, "phash64": 11111, "dhash64": 11111},
            {"paper_id": "PMC20", "figure": "f2.png", "vec_i8": q, "sha256": "2" * 64, "phash64": 22222, "dhash64": 22222},
        ],
    )

    monkeypatch.setattr(
        sweep.sys,
        "argv",
        [
            "sweep_panel_index_gcs.py",
            "--no-sync",
            "--shards-dir",
            str(shards_dir),
            "--modes",
            "sscd",
            "--state-file",
            str(state_file),
            "--only-new-shards",
            "--dry-run",
            "--out",
            str(out_file),
        ],
    )
    sweep.main()
    assert not state_file.exists()
    rows = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert (rows[0]["paper_a"], rows[0]["paper_b"]) == ("PMC10", "PMC20")

    # Non-dry-run advances watermark
    monkeypatch.setattr(
        sweep.sys,
        "argv",
        [
            "sweep_panel_index_gcs.py",
            "--no-sync",
            "--shards-dir",
            str(shards_dir),
            "--modes",
            "sscd",
            "--state-file",
            str(state_file),
            "--only-new-shards",
            "--out",
            str(out_file),
        ],
    )
    sweep.main()
    assert sweep.load_shard_watermark(state_file) == {"s1.parquet"}


def test_spot_keeper_default_index_emission_and_opt_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured_envs: list[dict[str, str]] = []

    def fake_run(_cmd, *, env, **_kw):
        captured_envs.append(dict(env))
        return subprocess.CompletedProcess(args=_cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(keeper.subprocess, "run", fake_run)

    # Default normal launch (even with non-blood image tag) emits BOTH SSCD panel + numeric indexes
    assert keeper.launch_vm(
        project="mbuffett-personal",
        image="us-central1-docker.pkg.dev/p/r/scanner:latest",
        vm_name="science-audit-spot-prio-0101-1",
        zone="us-central1-a",
        machine_type="n2-highcpu-32",
        workers=28,
        scan_mode="normal",
        corpus_filter="openalex_pdf",
        max_hours=4,
        max_papers=15000,
        min_priority=10000.0,
    )
    env_default = captured_envs[-1]
    assert env_default["BATCH_EMIT_PANEL_INDEX_GCS"] == "gs://mbuffett-science-audit-corpus/panel_index/shards_sscd_v2"
    assert env_default["BATCH_EMIT_NUMERIC_INDEX_GCS"] == "gs://mbuffett-science-audit-corpus/numeric_index/shards"
    assert "BATCH_NO_EMIT_INDEXES" not in env_default

    # Opt-out via emit_indexes=False clears both env vars and sets BATCH_NO_EMIT_INDEXES=1
    monkeypatch.setenv("BATCH_EMIT_PANEL_INDEX_GCS", "gs://ambient/panel")
    monkeypatch.setenv("BATCH_EMIT_NUMERIC_INDEX_GCS", "gs://ambient/numeric")
    assert keeper.launch_vm(
        project="mbuffett-personal",
        image="us-central1-docker.pkg.dev/p/r/scanner:latest",
        vm_name="science-audit-spot-prio-0101-2",
        zone="us-central1-a",
        machine_type="n2-highcpu-32",
        workers=28,
        scan_mode="normal",
        corpus_filter="pmc_oa",
        max_hours=4,
        max_papers=15000,
        emit_indexes=False,
    )
    env_off = captured_envs[-1]
    assert env_off["BATCH_NO_EMIT_INDEXES"] == "1"
    assert "BATCH_EMIT_PANEL_INDEX_GCS" not in env_off
    assert "BATCH_EMIT_NUMERIC_INDEX_GCS" not in env_off

    # Custom index URIs propagate cleanly through CLI main()
    monkeypatch.setattr(keeper, "STATE_DIR", tmp_path)
    monkeypatch.setattr(keeper, "STATE_FILE", tmp_path / "fleet_keeper_state.json")
    monkeypatch.setattr(keeper, "requeue_stale_oa_claims", lambda *_a, **_kw: 0)
    monkeypatch.setattr(keeper, "global_cpu_quota", lambda _project: (512, 0))
    monkeypatch.setattr(keeper, "resolve_scanner_image", lambda _project: "img:latest")
    monkeypatch.setattr(keeper, "list_active_spot_vms", lambda _project, vm_prefix=keeper.VM_PREFIX: [])
    monkeypatch.setattr(keeper.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        keeper,
        "queue_status",
        lambda **_kw: {"openalex_pdf_pending": 500, "oa_claimed": 0},
    )
    keeper.main(
        [
            "--min-priority",
            "10000",
            "--vm-prefix",
            "science-audit-spot-prio",
            "--target-vms",
            "1",
            "--panel-index-gcs",
            "gs://custom-bucket/panel_index/shards_sscd",
            "--numeric-index-gcs",
            "gs://custom-bucket/numeric_index/shards",
        ]
    )
    env_custom = captured_envs[-1]
    assert env_custom["BATCH_CORPUS_FILTER"] == "openalex_pdf"
    assert env_custom["BATCH_EMIT_PANEL_INDEX_GCS"] == "gs://custom-bucket/panel_index/shards_sscd"
    assert env_custom["BATCH_EMIT_NUMERIC_INDEX_GCS"] == "gs://custom-bucket/numeric_index/shards"


def test_launch_spot_scanner_sh_default_index_emission_and_opt_out(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()

    fake_gcloud = bin_dir / "gcloud"
    fake_gcloud.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
for arg in "$@"; do
  case "$arg" in
    --metadata-from-file=startup-script=*)
      src="${{arg#--metadata-from-file=startup-script=}}"
      cp "$src" "{capture_dir}/startup.sh"
      ;;
  esac
done
"""
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IXUSR)

    base_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "BATCH_SCANNER_IMAGE": "us-central1-docker.pkg.dev/mbuffett-personal/cloud-run-source-deploy/science-audit-batch-scanner:latest",
        "SPOT_VM_NAME": "science-audit-spot-test-1",
    }

    # 1. Default normal launch emits BOTH SSCD panel + numeric index GCS URIs
    res = subprocess.run(["bash", str(LAUNCH_SCRIPT)], env=base_env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    startup = (capture_dir / "startup.sh").read_text()
    assert "BATCH_EMIT_PANEL_INDEX_GCS=%s\\n' \"gs://mbuffett-science-audit-corpus/panel_index/shards_sscd_v2\"" in startup
    assert "BATCH_EMIT_NUMERIC_INDEX_GCS=%s\\n' \"gs://mbuffett-science-audit-corpus/numeric_index/shards\"" in startup

    # 2. BATCH_NO_EMIT_INDEXES=1 disables both index env vars
    res_off = subprocess.run(
        ["bash", str(LAUNCH_SCRIPT)],
        env={**base_env, "BATCH_NO_EMIT_INDEXES": "1"},
        capture_output=True,
        text=True,
    )
    assert res_off.returncode == 0, res_off.stderr
    startup_off = (capture_dir / "startup.sh").read_text()
    assert "shards_sscd" not in startup_off
    assert "numeric_index/shards" not in startup_off


def test_keeper_counts_openalex_blast_radius_non_pmc_and_datacite_scratch_db(scratch_db) -> None:
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        conn.execute("TRUNCATE grade_s_candidates")
        conn.execute(
            """
            INSERT INTO grade_s_candidates
                (pmcid, corpus_source, priority_score, is_private, scan_status, claimed_at, impact_signals)
            VALUES
                ('OA1', 'openalex_pdf', 25000, FALSE, 'pending', NULL,
                    jsonb_build_object('openalex_pdf_gcs_uri', 'gs://b/oa1.pdf')),
                ('OA2', 'openalex_pdf', 9000, FALSE, 'pending', NULL,
                    jsonb_build_object('openalex_pdf_gcs_uri', 'gs://b/oa2.pdf')),
                ('OA3', 'openalex_pdf', 18000, FALSE, 'claimed', now() - interval '90 minutes',
                    jsonb_build_object('openalex_pdf_gcs_uri', 'gs://b/oa3.pdf')),
                ('BR1', 'blast_radius_non_pmc', 22000, FALSE, 'pending', NULL,
                    jsonb_build_object('openalex_pdf_gcs_uri', 'gs://b/br1.pdf')),
                ('BR2', 'blast_radius_non_pmc', 22000, FALSE, 'pending', NULL, '{}'::jsonb),
                ('BR3', 'blast_radius_non_pmc', 21000, FALSE, 'claimed', now() - interval '90 minutes',
                    jsonb_build_object('openalex_pdf_gcs_uri', 'gs://b/br3.pdf')),
                ('BR4', 'blast_radius_non_pmc', 21000, FALSE, 'claimed', now() - interval '90 minutes', '{}'::jsonb),
                ('DC1', 'datacite_repo', 15000, FALSE, 'pending', NULL, '{}'::jsonb),
                ('DC2', 'datacite_repo', 16000, FALSE, 'claimed', now() - interval '10 minutes', '{}'::jsonb),
                ('DC3', 'datacite_repo', 16000, TRUE, 'pending', NULL, '{}'::jsonb)
            """
        )
        conn.commit()

    # Requeues stale OA3 and BR3 (with openalex_pdf_gcs_uri), NOT BR4 (missing openalex_pdf_gcs_uri) or fresh DC2
    requeued = keeper.requeue_stale_oa_claims(75, min_priority=10000)
    assert requeued == 2

    status = keeper.queue_status(mode="normal", pending_limit=50000, min_priority=10000)
    assert status["openalex_pdf_pending"] == 2          # OA1 + requeued OA3 (OA2 < 10000 excluded)
    assert status["blast_radius_non_pmc_pending"] == 2  # BR1 + requeued BR3 (BR2/BR4 without openalex_pdf_gcs_uri excluded)
    assert status["datacite_repo_pending"] == 1         # DC1 (DC3 is_private excluded)
    assert status["oa_claimed"] == 1                    # DC2 remains actively claimed

    assert keeper.select_normal_corpus_filter(status) == "openalex_pdf"
    assert keeper.select_normal_corpus_filter({"blast_radius_non_pmc_pending": 2, "datacite_repo_pending": 1}) == "blast_radius_non_pmc"
    assert keeper.select_normal_corpus_filter({"datacite_repo_pending": 1}) == "datacite_repo"
