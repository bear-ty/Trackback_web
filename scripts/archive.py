"""Read-only adapters for the EMDB paired archive and RICH/MotionPRO triplet archive."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

FINAL = "be913738931be63e83cac9708f8f2252317670f52116c23b0fd072ceccd91986"
ARMS = ("raw", "full")
RUN = Path("experiments/GVRMR_head_cnn_joint_v1/direct_gt_wm/20261103_161921_g1")
REVIEW = Path("diagnostics/director_20261203")
BASIS = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float32)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def by_id(rows, key, value):
    matches = [row for row in rows if row[key] == value]
    require(len(matches) == 1, f"Expected one archive entry for {value}")
    return matches[0]


def ctrl_reference(path):
    with np.load(path) as z:
        quat = Rotation.from_matrix(z["R"]).as_quat()[:, [3, 0, 1, 2]]
        return np.column_stack((z["p"], quat, z["q"])), z["joint_names"].tolist()


def verify_run(archive):
    run = archive / RUN
    checkpoint = run / "checkpoints/last_model_head_cnn_joint_v1.pth"
    require(
        sha(checkpoint) == FINAL
        and read(run / "COMPLETE.json")["last_step"] == 20340
        and read(run / "resolved_config.json")["seed"] == 42,
        "Unrecognized refinement weights",
    )


def read_emdb(archive, case):
    cid = case["id"]
    require(cid.startswith("emdb__"), "Only external EMDB blocks supported")
    base = archive / RUN / "evaluation/external_emdb_last"
    manifest = read(base / "candidate_motion_manifest.json")
    row = by_id(manifest["rows"], "clip_id", cid)
    require(
        row["checkpoint_sha256"] == manifest["checkpoint_sha256"] == FINAL
        and row["checkpoint_step"] == 20340,
        cid,
    )
    pair = by_id(read(base / "native/batch_manifest.json")["pairs"], "name", cid)
    require(pair["paired_valid"] and pair["initial_state_max_abs_diff"] == 0, cid)
    target_path = base / "targets" / f"{cid}.pt"
    require(sha(target_path) == row["target_sha256"], cid)
    t = torch.load(target_path, map_location="cpu", weights_only=False)
    require(t["clip_id"] == cid and t["world"]["valid"], cid)
    p, rot, gt = (a.numpy() for a in (t["world"]["p"], t["world"]["R"], t["gt"]))
    human = p[:, None] + gt @ BASIS @ rot.transpose(0, 2, 1)
    rec = cid.split("__")[1]
    subj, action = rec.split("_", 1)
    frames = np.rint(np.asarray(t["meta"]["native_source_time_seconds"]) * 30).astype(int)
    paths = {}
    for arm, branch, reference in zip(ARMS, ("original", "corrected"), ("raw", "candidate")):
        ref = base / ("reference_" + reference) / f"{cid}.npz"
        native = base / "native" / cid / (branch + "_rollout.npz")
        summary = native.with_name(branch + "_rollout_summary.json")
        require(sha(ref) == row[reference + "_sha256"], cid)
        command = base / ("native_" + reference) / f"{cid}.npz"
        require(sha(command) == read(summary)["reference_sha256"], str(command))
        paths[arm] = (ref, native, summary)
    rgbs = dict(kind="EMDB", subject=subj, action=action, recording=rec)
    return paths, human, frames, t["valid"].numpy(), rgbs


def read_continuous_emdb(archive, case):
    rec = case["id"]
    base = archive / "diagnostics/paper_followthrough_20261119/long/independent10"
    capture = base / "capture" / rec
    binding = read(capture / "capture_audit.json")
    ident = binding["identity"]
    scored = read(base / "scored" / f"{rec}.json")
    contract = scored["identity"]
    require(
        ident["checkpoint_sha256"] == FINAL
        and ident["recording"] == rec
        and ident["mode"] == contract["mode"] == "independent10"
        and ident["whole_forward"]
        and contract["source_window"] == binding["window"],
        rec,
    )
    require(scored["shared_reset_history_clock"]["clock_common_prefix_exact"], rec)
    paths = {}
    for arm, branch, refname in zip(ARMS, ("original", "corrected"), ("raw", "candidate")):
        ref = capture / f"reference_{refname}.npz"
        native = base / "native" / rec / "pair" / f"{branch}_rollout.npz"
        summary = native.with_name(f"{branch}_rollout_summary.json")
        require(
            sha(ref) == binding["artifacts"][ref.name] == contract[f"capture_{refname}_sha256"], rec
        )
        require(sha(native) == contract[f"{branch}_rollout_sha256"], rec)
        cmd = base / "native_npz" / rec / refname / ref.name
        conversion = read(base / "native_npz" / rec / f"{refname}.json")["clips"][0]
        require(
            sha(cmd) == conversion["native_sha256"] == read(summary)["reference_sha256"]
            and conversion["source_sha256"] == sha(ref),
            rec,
        )
        paths[arm] = (ref, native, summary)
    gt = torch.load(base / "targets" / f"{rec}.pt", map_location="cpu", weights_only=False)
    rot = gt["world_R"].numpy()
    human = gt["world_p"].numpy()[:, None] + gt["gt"].numpy() @ BASIS @ rot.transpose(0, 2, 1)
    frames = ident["start"] + np.rint((gt["native_i"] + gt["native_alpha"]).numpy().ravel()).astype(
        int
    )
    require(frames[0] == binding["window"][0] and frames[-1] == binding["window"][1] - 1, rec)
    subject, action = rec.split("_", 1)
    return (
        paths,
        human,
        frames,
        gt["valid"].numpy(),
        dict(kind="EMDB", subject=subject, action=action, recording=rec),
    )


def read_triplet(archive, case):
    cid, dataset = case["id"], case["dataset"]
    panel = archive / REVIEW / dataset.lower()
    with (panel / "roster.csv").open() as f:
        row = by_id(csv.DictReader(f), "clip_id", cid)
    inputs = read(panel / "scores" / f"{cid}.json")["inputs"]
    stamp = read(panel / "cases" / cid / "capture.json")
    require(
        stamp["id"] == cid and read(archive / REVIEW / "identity.json")["full"]["sha256"] == FINAL,
        cid,
    )
    paths = {}
    for arm in ARMS:
        meta = inputs[arm]
        ref, native, summary = [Path(meta[k]) for k in ("ref", "native", "summary")]
        for k, p in [("ref", ref), ("native", native), ("summary", summary)]:
            require(sha(p) == meta[k + "_sha256"], str(p))
        require(
            sha(row[arm + "_cmd"])
            == stamp["command_sha"][arm]
            == read(summary)["reference_sha256"],
            cid,
        )
        paths[arm] = ref, native, summary
    with np.load(panel / "scores" / f"{cid}.npz") as z:
        frames = int(z["first_frame"]) + np.rint(z["native_i"] + z["native_alpha"]).astype(int)
        human, valid = z["gt_world"], z["gt_valid"]
        for arm, (ref, native, _) in paths.items():
            with np.load(native) as state, np.load(ref) as r:
                require(
                    np.array_equal(
                        state["next_state"][: int(z["survived_steps_" + arm])],
                        z["native_state_" + arm],
                    )
                    and np.array_equal(r["q"], z["ref_q_" + arm]),
                    cid,
                )
    rgbs = dict(kind=dataset, first=int(row["first_frame"]), id=cid)
    if dataset == "MotionPRO":
        require(float(row["world_path_m"]) > 2, "Expected dynamic MotionPRO group")
        rgbs.update(video=row["video"], kp=panel / "vision" / f"{cid}.pt")
    else:
        rgbs.update(take=row["take"], cam=row["camera"])
    return paths, human, frames, valid, rgbs


def load(archive, case):
    cid, steps = case["id"], case["steps"]
    loader = {"EMDB": read_emdb, "MotionPRO": read_triplet, "RICH": read_triplet}[case["dataset"]]
    if case.get("archive_protocol") == "independent10":
        require(case["dataset"] == "EMDB", cid)
        loader = read_continuous_emdb
    paths, human, frames, valid, rgb = loader(archive, case)
    states, refs, audit = {}, {}, {}
    for arm, (ref, native, summary) in paths.items():
        refs[arm], names = ctrl_reference(ref)
        with np.load(native) as z:
            states[arm] = z["next_state"][:steps, :36]
            indices = z["ref_frame"][:steps].astype(int)
            count = len(indices)
            require(
                np.array_equal(indices, np.minimum(np.arange(1, count + 1), len(refs[arm]) - 1)),
                cid,
            )
            if count < steps:
                require(z["terminated"][count - 1] and arm == "raw", cid)
        outcome = read(summary)
        audit[arm] = dict(
            steps=outcome["steps"],
            shown_steps=count,
            completed=outcome["completed"],
            termination=outcome["termination_reason"],
            reference_sha256=sha(ref),
            rollout_sha256=sha(native),
        )
        if arm == "raw":
            order = names
        else:
            require(
                order == names
                and np.array_equal(refs["raw"][:, :7], refs["full"][:, :7])
                and np.array_equal(refs["raw"][0], refs["full"][0]),
                cid,
            )
    require(
        len(states["full"]) == steps and valid[indices].all() and np.isfinite(human[indices]).all(),
        cid,
    )
    step = case["step"] - 1
    require(
        0 <= step < min(len(v) for v in states.values()),
        "Snapshot must be on a shared executed frame",
    )
    errors = {
        a: float(1000 * np.linalg.norm(states[a][step, :2] - human[indices[step], 0, :2]))
        for a in ARMS
    }
    return dict(
        states=states,
        refs={a: v[indices] for a, v in refs.items()},
        human=human[indices],
        frames=frames[indices],
        rgb=rgb,
        order=order,
        audit=audit,
        errors=errors,
    )
