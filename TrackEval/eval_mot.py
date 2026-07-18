#!/usr/bin/env python3
"""
Simple MOT evaluation script for BoxMOT C++ results
Computes basic metrics: HOTA, MOTA, IDF1 using TrackEval
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def find_trackeval_scripts():
    """Find TrackEval scripts from local installation or venv."""
    # eval_mot.py lives inside playground/TrackEval/ — that folder IS TrackEval
    trackeval_dir = Path(__file__).parent
    trackeval_script = trackeval_dir / "scripts" / "run_mot_challenge.py"

    if trackeval_script.exists():
        return trackeval_script

    # Fall back to venv-installed trackeval package
    venv_python = trackeval_dir.parent.parent / "venv" / "bin" / "python"
    if venv_python.exists():
        try:
            result = subprocess.run(
                [str(venv_python), "-c",
                 "import trackeval; print('trackeval imported successfully\n')"],
                capture_output=True,
                text=True,
                timeout=5
            )

            if result.returncode == 0:
                print(f"✓ trackeval is installed in venv")

                result = subprocess.run(
                    [str(venv_python), "-c",
                     "import trackeval; print(trackeval.__file__)"],
                    capture_output=True,
                    text=True,
                    timeout=5
                )

                if result.returncode == 0:
                    trackeval_init = Path(result.stdout.strip())
                    trackeval_pkg_dir = trackeval_init.parent
                    script_path = trackeval_pkg_dir / "scripts" / "run_mot_challenge.py"

                    if script_path.exists():
                        print(f"✓ Found run_mot_challenge.py in venv trackeval package")
                        return script_path

        except Exception as e:
            print(f"Error locating TrackEval script in venv: {e}")

    return None


def patch_trackeval_numpy(root: Path):
    """Patch TrackEval to fix numpy 2.0 compatibility issues."""
    import re

    deprecated_types = {
        'float': 'float64',
        'int': 'int64',
        'bool': 'bool_',
        'complex': 'complex128'
    }

    for file_path in root.rglob("*.py"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            original_content = content
            for deprecated, replacement in deprecated_types.items():
                pattern = rf'\bnp\.{deprecated}\b'
                content = re.sub(pattern, f'np.{replacement}', content)

            if content != original_content:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
        except Exception:
            pass


def download_trackeval_scripts(dest: Path):
    """Download TrackEval repository scripts."""
    if dest.exists():
        patch_trackeval_numpy(dest)
        return

    print(f"Downloading TrackEval to {dest}...")
    repo_url = "https://github.com/JonathonLuiten/TrackEval/archive/refs/heads/master.zip"
    zip_file = dest.parent / "TrackEval-master.zip"

    try:
        urllib.request.urlretrieve(repo_url, zip_file)

        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            zip_ref.extractall(dest.parent)

        extracted = dest.parent / "TrackEval-master"
        if extracted.exists():
            extracted.rename(dest)

        zip_file.unlink()
        patch_trackeval_numpy(dest)
    except Exception as e:
        print(f"Warning: Could not download TrackEval: {e}")
        if zip_file.exists():
            zip_file.unlink()


def main():
    parser = argparse.ArgumentParser(description='Evaluate MOT tracking results')
    parser.add_argument('--gt_folder', type=str, required=True,
                        help='Path to ground truth folder (e.g., MOT17-mini/train)')
    parser.add_argument('--trackers_folder', type=str, required=True,
                        help='Path to tracker results folder')
    parser.add_argument('--tracker_name', type=str, default='bytetrack',
                        help='Name of the tracker (default: bytetrack)')
    parser.add_argument('--no_trackeval', action='store_true',
                        help='Skip TrackEval and only do basic validation')
    parser.add_argument('--skip_validation', action='store_true',
                        help='Skip basic validation and go straight to TrackEval')

    args = parser.parse_args()

    trackeval_script = find_trackeval_scripts()
    if trackeval_script is None:
        print("Error: Could not find TrackEval scripts.")
        print("Please install trackeval with: uv pip install trackeval")
        print("Or download TrackEval repository manually.")
        return 1

    # playground/TrackEval/ → parent = playground/ → parent = sv_mot/
    sv_mot_root = Path(__file__).parent.parent
    venv_python = sv_mot_root / "venv" / "bin" / "python"
    if venv_python.exists():
        python_exe = str(venv_python)
    else:
        python_exe = sys.executable

    gt_folder = Path(args.gt_folder).resolve()
    trackers_folder = Path(args.trackers_folder).resolve()

    if not gt_folder.exists():
        print(f"Error: GT folder not found: {gt_folder}")
        return 1

    if not trackers_folder.exists():
        print(f"Error: Trackers folder not found: {trackers_folder}")
        return 1

    seq_dirs = [d for d in gt_folder.iterdir() if d.is_dir() and (d / "img1").exists()]

    if not args.skip_validation:
        print(f"Found {len(seq_dirs)} sequences")
        print("\nResults validation:")
        print("-" * 50)

        all_valid = True
        for seq_dir in sorted(seq_dirs):
            seq_name = seq_dir.name
            result_file = trackers_folder / f"{seq_name}.txt"

            if result_file.exists():
                with open(result_file) as f:
                    lines = [l for l in f if l.strip() and not l.startswith('#')]
                print(f"✓ {seq_name}: {len(lines)} tracked objects")
            else:
                print(f"✗ {seq_name}: Result file not found")
                all_valid = False

        if not all_valid:
            print("\n✗ Some sequences are missing results")
            return 1

    if not args.no_trackeval:
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                tracker_dir = tmp_path / args.tracker_name / "data"
                tracker_dir.mkdir(parents=True)

                for seq_dir in sorted(seq_dirs):
                    seq_name = seq_dir.name
                    result_file = trackers_folder / f"{seq_name}.txt"
                    if result_file.exists():
                        dest_file = tracker_dir / f"{seq_name}.txt"
                        shutil.copy2(result_file, dest_file)
                    else:
                        print(f"  Warning: {seq_name}.txt not found in source")

                split = "train"
                if "test" in str(gt_folder).lower():
                    split = "test"
                elif gt_folder.name == "test":
                    split = "test"

                seq_names = [seq_dir.name for seq_dir in sorted(seq_dirs)]

                cmd_args = [
                    "--GT_FOLDER", str(gt_folder),
                    "--BENCHMARK", "",
                    "--TRACKERS_FOLDER", str(tmp_path),
                    "--TRACKERS_TO_EVAL", args.tracker_name,
                    "--SPLIT_TO_EVAL", split,
                    "--METRICS", "HOTA", "CLEAR", "Identity",
                    "--USE_PARALLEL", "False",
                    "--TRACKER_SUB_FOLDER", "data",
                    "--PRINT_CONFIG", "False",
                    "--OUTPUT_DETAILED", "True",
                    "--OUTPUT_SUMMARY", "True",
                    "--PRINT_ONLY_COMBINED", "True",
                    "--SKIP_SPLIT_FOL", "True",
                    "--GT_LOC_FORMAT", "{gt_folder}/{seq}/gt/gt.txt",
                    "--TIME_PROGRESS", "False",
                    "--SEQ_INFO", *seq_names,
                ]

                if not isinstance(trackeval_script, Path):
                    print("Error: TrackEval script not found.")
                    return 1

                cmd = [python_exe, str(trackeval_script)] + cmd_args
                result = subprocess.run(cmd, capture_output=True, text=True)

                if result.returncode == 0:
                    print(result.stdout)
                    print("✓ Evaluation completed successfully!")
                else:
                    print("Error running TrackEval:")
                    print(result.stderr)
                    if result.stdout:
                        print(result.stdout)
                    return 1

        except ImportError:
            print("Error: TrackEval not available.")
            print("Install with: uv pip install trackeval")
            return 1
        except Exception as e:
            print(f"Error running TrackEval: {e}")
            import traceback
            traceback.print_exc()
            return 1
    else:
        print("\n✓ All sequences processed successfully!")
        print(f"\nResults are ready for evaluation.")
        print(f"To compute detailed metrics with TrackEval:")
        print(f"  python3 {sys.argv[0]} --gt_folder {gt_folder} --trackers_folder {trackers_folder}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
