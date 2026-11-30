"""Run the datagen pipeline from the command line (no web UI).

Reuses the same functions as app/server.py, so the output matches the UI.

Examples:
  # Phase 0+1: extract frames + remove background + accept class
  python3 scripts/run_pipeline.py extract --videos ~/Downloads/detergent --class detergent

  # Phase 2: synthesize exactly 1000 images (60/40 train/val from config.yaml)
  python3 scripts/run_pipeline.py synth --num-images 1000

  # Phase 3: train YOLO (settings from config.yaml → phase3)
  python3 scripts/run_pipeline.py train

  # Phase 4: evaluate a video with a trained model
  python3 scripts/run_pipeline.py eval --video clip.mp4 --model runs/detect/train/weights/best.pt

  # Everything up to synthesis in one go
  python3 scripts/run_pipeline.py all --videos ~/Downloads/detergent --class detergent --num-images 1000
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "app"))

import server as S  # noqa: E402


# ── Console logging instead of the web job state ──────────────────────────────

_last_pct = {"v": -1}


def _log(line: str) -> None:
    print(line, flush=True)


def _set_job(**updates) -> None:
    S.job.update(updates)
    pct = updates.get("percent")
    if pct is not None and pct != _last_pct["v"]:
        _last_pct["v"] = pct
        print(f"  [{pct:3d}%] {updates.get('message', updates.get('stage', ''))}", flush=True)
    if updates.get("error"):
        print(f"ERROR: {updates['error']}", flush=True)


S.append_log = _log
S.set_job = _set_job

timings: dict[str, float] = {}


class timed:
    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        print(f"\n=== {self.name} ===", flush=True)
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        timings[self.name] = dt
        print(f"=== {self.name}: {S.format_duration(dt)} ===", flush=True)


# ── Phase 0 + 1: frames → rembg → accept ─────────────────────────────────────

def phase_extract(videos: Path, class_name: str, images_per_video: int) -> None:
    S.ensure_dirs()
    vids = sorted(p for p in videos.rglob("*") if p.suffix.lower() in S.VIDEO_EXTENSIONS)
    if not vids:
        raise SystemExit(f"No videos found in {videos}")

    # Fresh workspace for this class (same as the UI's "Process Videos").
    for d in (S.VIDEO_DIR, S.IMAGE_DIR, S.MASK_DIR, S.REMBG_DIR):
        shutil.rmtree(d, ignore_errors=True)
    S.ensure_dirs()
    dst = S.VIDEO_DIR / class_name
    dst.mkdir(parents=True, exist_ok=True)
    for v in vids:
        shutil.copy2(v, dst / v.name)
    print(f"Copied {len(vids)} video(s) to {dst}")

    with timed("Phase 0: frame extraction"):
        S.run_step("Frame stride", 20, [
            sys.executable, str(S.FRAME_STRIDE_SCRIPT),
            "--input", str(S.VIDEO_DIR), "--output", str(S.IMAGE_DIR),
            "--images-per-video", str(images_per_video), "--device", "auto",
        ])

    with timed("Phase 1: background removal"):
        S.run_step("Background remove", 60, [
            sys.executable, str(S.REMBG_SCRIPT),
            "--input", str(S.IMAGE_DIR), "--output", str(S.REMBG_DIR),
            "--mask-output", str(S.MASK_DIR), "--device", "cuda",
        ])
        info = S.rename_to_convention(class_name)
        print(f"Renamed: {info}")

    # Accept class: copy cutouts + masks into workspace/data/phase1/<class>/
    with S.app.app_context():
        shutil.rmtree(S.PHASE1_DIR / class_name, ignore_errors=True)
        resp = S.phase0_accept(class_name)
        data = resp.get_json() if hasattr(resp, "get_json") else resp[0].get_json()
    print(f"Accepted class: {data.get('copied_images')} images, {data.get('copied_masks')} masks")


# ── Phase 2: synthesis with an exact image count ─────────────────────────────

def phase_synth(num_images: int) -> None:
    S.ensure_dirs()
    with timed("Phase 2: prepare (distractors, sources, sizing)"):
        S.ensure_distractor_cutouts()
        names = sorted(
            d.name for d in S.PHASE1_DIR.iterdir()
            if d.is_dir() and S.image_files(d / "images")
        )
        if not names:
            raise SystemExit("No accepted classes in workspace/data/phase1. Run 'extract' first.")
        backgrounds = S.image_files(S.BG_DIR)
        if not backgrounds:
            raise SystemExit(f"No backgrounds in {S.BG_DIR}")

        shutil.rmtree(S.SYNTH_IMAGE_DIR, ignore_errors=True)
        S.SYNTH_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

        rng = random.Random()
        device = S.datagen_device()
        profiles = S.load_object_profiles()
        sources = S._build_sources(names)
        bg_pool = S._build_bg_pool_per_class(names, backgrounds, profiles)
        scale_min = float(S.get_cfg("phase2", "scale_min", default=0.166667))
        scale_max = float(S.get_cfg("phase2", "scale_max", default=1.0))
        rows = max(1, S.get_cfg("phase2", "position_grid_rows", default=6))
        cols = max(1, S.get_cfg("phase2", "position_grid_cols", default=6))
        cells = [(r, c) for r in range(rows) for c in range(cols)]

        # The UI derives the count from object pixel size (steps × cells).
        # Here we fix the count instead: spread the scale sweep over
        # ceil(N / cells) steps so every cell × scale is still covered.
        steps = max(1, math.ceil(num_images / len(cells)))
        class_steps = {n: steps for n in names}
        print(f"Classes: {names} | backgrounds: {len(backgrounds)} | device: {device}")
        print(f"{num_images} images = {steps} scale steps × {len(cells)} cells "
              f"(scale {scale_max}→{scale_min})")

    with timed(f"Phase 2: synthesize {num_images} images"):
        saved = S.synthesize_split(
            "train", num_images, names=names, bg_pool_per_class=bg_pool, rng=rng,
            device=device, object_profiles=profiles, progress_start=0, progress_end=100,
            sources=sources, min_scale=scale_min, position_cells_logical=cells,
            pos_rows=rows, pos_cols=cols, scale_steps=steps, class_steps=class_steps,
            scale_min=scale_min, scale_max=scale_max,
        )

    with timed("Phase 2: train/val split + yaml"):
        train_pct = S.get_cfg("phase2", "train_pct", default=60)
        val_pct = S.get_cfg("phase2", "val_pct", default=40)
        n_train, n_val = S.random_split_train_val(val_pct / max(1, train_pct + val_pct), rng)
        S.write_yaml(names)
    print(f"Saved {saved} images → train {n_train} / val {n_val} in {S.SYNTH_IMAGE_DIR}")
    gen_time = timings[f"Phase 2: synthesize {num_images} images"]
    print(f"Throughput: {saved / gen_time:.2f} img/s ({gen_time / saved * 1000:.1f} ms/img)")


# ── Phase 3 / 4 ───────────────────────────────────────────────────────────────

def phase_train() -> None:
    with timed("Phase 3: training"):
        S.train_model()


def phase_eval(video: Path, model: Path) -> None:
    with timed("Phase 4: evaluation"):
        S.evaluate_video(video, model)
    print(json.dumps(S.snapshot_phase4(), indent=2, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "all"):
        p = sub.add_parser(name)
        p.add_argument("--videos", type=Path, required=True, help="Folder of videos for one class")
        p.add_argument("--class", dest="class_name", required=True, help="Class name")
        p.add_argument("--images-per-video", type=int, default=None)
        if name == "all":
            p.add_argument("--num-images", type=int, default=1000)
    p = sub.add_parser("synth")
    p.add_argument("--num-images", type=int, default=1000)
    sub.add_parser("train")
    p = sub.add_parser("eval")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    args = ap.parse_args()

    S.ensure_config_defaults()
    S.load_config()

    total0 = time.perf_counter()
    if args.cmd in ("extract", "all"):
        ipv = args.images_per_video or S.get_cfg("phase0", "images_per_video", default=108)
        phase_extract(args.videos.expanduser(), args.class_name, ipv)
    if args.cmd in ("synth", "all"):
        phase_synth(args.num_images)
    if args.cmd == "train":
        phase_train()
    if args.cmd == "eval":
        phase_eval(args.video, args.model)

    print("\n──── Timing summary ────")
    for k, v in timings.items():
        print(f"  {k:<50} {S.format_duration(v)}")
    print(f"  {'TOTAL':<50} {S.format_duration(time.perf_counter() - total0)}")


if __name__ == "__main__":
    main()
