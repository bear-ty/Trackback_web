# TrackBack project page

A static project page with the arXiv manuscript, Figures 1 and 2, website panels A (paper Fig. 5A) and B (paper Fig. 3C), and five synchronized, four-view replays. The paper, fonts, figures and video files are served locally. To preview with byte-range seeking:

```sh
python3 serve.py --port 8765
```

Open <http://127.0.0.1:8765/>. The same files can be served under a GitHub Pages repository path.

## Files

| Path | Contents |
| --- | --- |
| `index.html`, `styles.css`, `gallery.js` | Manuscript content, visual design and four-video player |
| `assets/figures/`, `assets/paper/` | Paper figure exports, the standalone waterfall (A) and joint edits (B) panels for the results section, and the matching manuscript PDF |
| `scripts/cases.json` | Published recordings, window lengths, camera settings and descriptions |
| `assets/cases/<slug>/` | Four MP4s, per-tile posters, a four-view poster and the source record |
| `scripts/render_web_cases.py` | Validated archive loading, rendering and atomic per-file export |
| `scripts/archive.py`, `rgb.py`, `studio.py` | Archive bindings, synchronized anonymized RGB and mesh renderer |
| `review/` | Full-page browser screenshots, gallery detail and machine-readable playback/media checks |

Update the authors and citation together in `index.html` when the author list is finalized. The arXiv button awaits a public identifier. The Code button awaits the public repository URL.

## Render from the project archive

The renderer requires Python with MuJoCo (MjSpec API), NumPy, SciPy, OpenCV, Pillow and PyTorch for reading trusted archived target files. It also requires FFmpeg with libx264, the original G1 visual MJCF with its meshes, access to the motion archives and access to the RGB datasets. EMDB and RICH image roots can be supplied with `--emdb`, `--rich` and `--rich-features`. MotionPRO uses the original video paths in its recording roster. On the project server:

```sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1
export LD_LIBRARY_PATH=/nasdata/tianyu/conda_env/motionrender_osmesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=3
/nasdata/tianyu/conda_env/tram_beyondretarget/bin/python scripts/render_web_cases.py \
  --archive /data1/tianyu/SuperEstimate \
  --robot /home/tianyu/code/SuperEstimate/artifacts/sm_180000/data/g1_description/g1_29dof.xml \
  --ffmpeg /home/tianyu/code/.codex-tasks/brplus-media-20261101/tools/ffmpeg-7.0.2-amd64-static/ffmpeg \
  --case indoor-walk
```

Omit `--case` to export the full roster. Use `--posters-only --out /tmp/trackback-preview` to inspect a selected shared frame before encoding. The studio poses the actual G1 mesh from stored joint and floating-base states via forward kinematics. It never steps a simulator or queries a policy.

## Replay provenance and timing

All five cases link to TrackBack seed 42, LAST-20340, SHA-256 `be913738931be63e83cac9708f8f2252317670f52116c23b0fd072ceccd91986`. The provenance adapter verifies this weight file, checkpoint step and seed, command hashes, locked reference roots, initial joint pose, controller frame order and registered targets before rendering. The joint order must match the visual MJCF. Per-case `source.json` gives the Raw and TrackBack rollout and reference hashes, shown steps, archived completion status, source RGB frame range, and the two measured Hum-XY values at the indicated shared control step.

| Case | Archived source | Web window |
| --- | --- | ---: |
| EMDB sitting | Official P9 paired short rollout | 2.56 s |
| EMDB outdoor walk | Official P0 paired short rollout, as in Fig. 1 | 2.56 s |
| EMDB indoor turn | Official paired block `emdb__P4_35_indoor_walk__000000`, RGB frames 22–97 | 2.56 s |
| MotionPRO standing turn | `reserve_0924_dw_2024-09-24-10-05-03`, first 275 transitions, RGB frames 8433–8597 | 5.50 s |
| RICH P13 | First 260 transitions of the same outdoor balance recording | 5.20 s |

Each video frame represents one archived 50 Hz transition, starting at transition 1. RGB and human landmarks use that transition's stored reference-frame index. Hum-XY measures the Euclidean horizontal pelvis-to-human distance. The indoor turn and standing turn show the average over the displayed clip and its last 50 transitions. A time-stamped value on another case denotes one shared snapshot after reset. At Raw's P9 height termination, its complete rendered tile, including the trail and human overlay, holds on the terminal image. Both execution views use the same camera, scale and lighting. The reference overlay re-centers both root positions together at their true joint-edit amplitude. Subject face masks follow the original per-frame 2D landmarks.

The three EMDB clips use their complete official paired windows. The MotionPRO and RICH clips are uninterrupted excerpts from longer recordings. The MotionPRO excerpt ends at 5.50 s. Both arms of its underlying replay eventually reached the root-height termination at transition 1178. These selected clips illustrate individual motions; the paper figures report benchmark-level results. SONIC and non-RGB LaFAN1 were inspected separately. Their sampled poses showed smaller visual separations, so the gallery focuses on the real-video cases. The SONIC result remains in the manuscript highlights.
