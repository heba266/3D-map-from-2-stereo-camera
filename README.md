# Assignment 3: What Is Around Me?

Use the separately supplied handout for the questions and report requirements.
Run all commands below from this folder, which contains `code/` and `data/`.

## 1. Set up

Use Python 3.10 or newer. Create an environment with `python -m venv .venv`
(`python3` on macOS or Linux), then activate it:

- Windows Command Prompt: `.venv\Scripts\activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`. If PowerShell refuses to
  run scripts, first run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
  It applies to this window only. Then run the activation line again.
- Git Bash: `source .venv/Scripts/activate`
- macOS or Linux: `source .venv/bin/activate`

```bash
python -m pip install -r code/requirements.txt
python code/run.py preview
```

Preview works before you implement anything and saves sample stereo images in
`results/preview/`. No GPU or separate 3D viewer installation is needed.

## 2. Complete the TODOs

| File | Your work |
|---|---|
| `code/geometry.py` | Projection, fundamental matrix, triangulation (1.1–1.3) |
| `code/stereo.py` | SSD matching and left-right consistency (2.1–2.2) |
| `code/reconstruction.py` | Disparity to 3D and camera to world (3.1–3.2) |
| `code/bonus.py` | Optional ZNCC cost only |

Edit the marked TODO regions. You may add small helpers in these files.
Their docstrings specify inputs and outputs. `helpers.py` and `_provided/`
contain supplied code and need no changes. Camera paths are already supplied.

Check one question as you go, for example `python code/check.py 2.1`.
`python code/check.py all` checks all seven required TODOs. Unfinished TODOs
are expected to fail. The core checks and runs do not require the bonus.

## 3. Generate the required outputs

Run these in order after implementing the required functions:

```bash
python code/check.py all
python code/run.py geometry
python code/run.py experiments
python code/run.py map --sequence vkitti --window auto
python code/run.py map --sequence kitti --window auto
```

`--window auto` uses the window selected by `experiments`. Figures, tables,
and maps are saved in `results/`. The final runs use all 76 Virtual KITTI pairs
(15.0 seconds) and 96 real KITTI pairs (19.7 seconds). Together the runs write
about 450 MB to `results/`.

For a short debugging run, use a separate output folder:

```bash
python code/run.py map --sequence kitti --window 9 --max-frames 10 --output results_quick
```

## 4. View your maps

Open `results/Map_Viewer.html` in a desktop browser after a map run. It works
offline and contains your generated maps. Drag to look, W/A/S/D to move,
Q/E to move down/up, and Shift to move faster. Use **Fit** to see the whole map, **Reset** to return to the selected camera,
and **Settings > Save PNG** to save a report image.

## Optional bonus

After completing `code/bonus.py`, run:

```bash
python code/check.py bonus
python code/run.py bonus
```

The comparison figures and table appear in `results/bonus/`.
Optional 3D comparison, beyond the bonus report requirements (about 10 minutes
and 900 MB):

```bash
python code/run.py map --window 9 --output results_compare
python code/run.py map --method zncc --window 9 --output results_compare
```

Open `results_compare/Map_Viewer.html` to switch between SSD and ZNCC.

## Submit

Submit `code/` and your PDF report as specified in the handout. Leave out
data, environments, caches, and generated result folders. Dataset attribution
is retained in `data/DATA_LICENSES.md`. Keep it with any copy of the data.
