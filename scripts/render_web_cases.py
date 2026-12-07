#!/usr/bin/env python3
"""Render synchronized website tiles from archived CPU data and MuJoCo meshes only."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from archive import ARMS, FINAL, load, read, verify_run
from rgb import SourceVideo
from studio import FULL, RAW, H, W, Studio

SITE = Path(__file__).resolve().parents[1]
TILES = ("input", "ref_overlay", "raw_exec", "trackback_exec")


@contextmanager
def encoder(ffmpeg, path):
    args = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "50",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "21",
        "-y",
        str(path),
    ]
    p = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        yield p.stdin
    finally:
        p.stdin.close()
        if p.wait():
            raise RuntimeError(f"Failed to encode {path}")


def source_record(case, data):
    record = dict(
        dataset=case["dataset"],
        id=case["id"],
        refinement_sha256=FINAL,
        seed=42,
        checkpoint_step=20340,
        steps=case["steps"],
        fps=50,
        matched_step=case["step"],
        rgb_first_frame=int(data["frames"][0]),
        rgb_last_frame=int(data["frames"][-1]),
        hum_xy_mm=data["errors"],
        archive=data["audit"],
        protocol=case.get("archive_protocol", "external paired replay"),
    )
    # A frozen terminal image is a playback convenience, never a scored transition.
    if all(len(data["states"][arm]) == case["steps"] for arm in ARMS):
        errors = {
            arm: 1000 * np.linalg.norm(states[:, :2] - data["human"][:, 0, :2], axis=1)
            for arm, states in data["states"].items()
        }
        record["window_mean_hum_xy_mm"] = {arm: float(e.mean()) for arm, e in errors.items()}
        if case["steps"] >= record["fps"]:
            record["last_second_mean_hum_xy_mm"] = {
                arm: float(e[-record["fps"]:].mean()) for arm, e in errors.items()
            }
    return record


def execution_centers(case, human, states):
    # Camera follows the same human XY in both execution panels; the rescue camera
    # is fixed in the world so the held terminal image never introduces a camera cut.
    centers = human[:, 0, :2].copy()
    if len(states["raw"]) < len(centers):
        centers[:] = np.median(centers, axis=0)
    elif case.get("camera_track") == "shared":
        roots = np.stack([centers, states["raw"][:, :2], states["full"][:, :2]])
        centers = (roots.min(0) + roots.max(0)) * 0.5
    return centers


def render(args, case):
    data = load(args.archive, case)
    human, states, refs = data["human"], data["states"], data["refs"]
    vid = SourceVideo(data["rgb"], data["frames"], args.emdb, args.rich, args.rich_features)
    studio = Studio(args.robot, data["order"])
    out = args.out / case["slug"]
    out.mkdir(parents=True, exist_ok=True)
    az, el = case["azimuth"], case["elevation"]
    centers = execution_centers(case, human, states)
    distance = case.get("distance", 2.95 if case["slug"] == "sitting" else 3.0)
    paths = {a: states[a][:, :2] for a in ARMS}
    poster = case["step"] - 1
    try:
        with TemporaryDirectory(dir=out) as temp, ExitStack() as stack:
            tmp = Path(temp)
            writers = (
                []
                if args.posters_only
                else [stack.enter_context(encoder(args.ffmpeg, tmp / (n + ".mp4"))) for n in TILES]
            )
            for i in ([poster] if args.posters_only else range(len(human))):
                center = np.r_[centers[i], 0.66]
                refposes = [refs[a][i].copy() for a in ARMS]
                for pose in refposes:
                    pose[:2] = 0.0
                overlay = studio.render(
                    refposes[1],
                    FULL,
                    [0, 0, 0.69],
                    az,
                    -11,
                    case.get("reference_distance", 2.65),
                    ghost=refposes[0],
                )
                frames = [vid.frame(i), overlay]
                for a, col in zip(ARMS, (RAW, FULL)):
                    k = min(i, len(states[a]) - 1)
                    if a == "raw" and i > k and not args.posters_only:
                        image = last_raw
                    else:
                        image = studio.render(
                            states[a][k],
                            col,
                            center,
                            az,
                            el,
                            distance,
                            human=human[k],
                            tracks=(paths[a][: k + 1], human[: k + 1, 0, :2]),
                        )
                        if a == "raw":
                            last_raw = image.copy()
                    frames.append(image)
                for n, frame in zip(TILES, frames):
                    if i == poster:
                        Image.fromarray(frame).save(tmp / (n + ".jpg"), quality=90)
                if i == poster:
                    Image.fromarray(np.hstack(frames)).save(tmp / "poster.jpg", quality=90)
                for stream, frame in zip(writers, frames):
                    stream.write(frame.tobytes())
            stack.close()
            (tmp / "source.json").write_text(json.dumps(source_record(case, data), indent=2) + "\n")
            for f in tmp.iterdir():
                f.replace(out / f.name)
        print(case["slug"], data["errors"], flush=True)
    finally:
        studio.close()
        vid.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--robot", type=Path, required=True, help="G1 29-DOF visual MJCF")
    p.add_argument("--emdb", type=Path, default=Path("/nasdata/jinrui/EMDB"))
    p.add_argument("--rich", type=Path, default=Path("/nasdata/jinrui/RICH/val_data/images/val"))
    p.add_argument(
        "--rich-features",
        type=Path,
        default=Path("/nasdata/tianyu/other_dataset_result/RICH/gvhmr"),
    )
    p.add_argument("--cases", type=Path, default=SITE / "scripts/cases.json")
    p.add_argument("--out", type=Path, default=SITE / "assets/cases")
    p.add_argument("--case", action="append", help="Render one slug; repeatable")
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    p.add_argument("--posters-only", action="store_true")
    args = p.parse_args()
    verify_run(args.archive)
    cases = read(args.cases)
    if args.case:
        if set(args.case) - {c["slug"] for c in cases}:
            p.error("Unknown case")
        cases = [c for c in cases if c["slug"] in args.case]
    for case in cases:
        render(args, case)


if __name__ == "__main__":
    main()
