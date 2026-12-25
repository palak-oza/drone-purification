"""Look inside the extracted NDFT meta-data so you can fill the `ndft:` config block.

Prints every file, its size, and the first lines of text files, then checks
how many VisDrone val image names appear in each file.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, p


def main():
    cfg = load_config()
    root = p(cfg["paths"]["ndft_meta"])
    val_names = {f.stem for f in (p(cfg["paths"]["visdrone_val"]) / "images").glob("*.jpg")}
    files = sorted(f for f in root.rglob("*") if f.is_file())
    if not files:
        print(f"No files under {root}. Did scripts/download_data.sh extract the archive?")
        return
    for f in files:
        print(f"\n=== {f.relative_to(root)}  ({f.stat().st_size} bytes)")
        if f.suffix.lower() in {".txt", ".csv", ".json", ".lst", ""}:
            text = f.read_text(errors="replace")
            for line in text.splitlines()[:8]:
                print("   ", line[:160])
            hits = sum(1 for n in val_names if n in text)
            print(f"    -> contains {hits} of {len(val_names)} VisDrone val image names")
        else:
            print("    (binary file; open it in Python, e.g. scipy.io.loadmat for .mat)")


if __name__ == "__main__":
    main()
