import os
import shutil
from pathlib import Path

def flatten_and_copy_images(
    src_root="cropped_out",
    dst_root="all_images_flat",
    exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"),
):
    src_root = Path(src_root)
    dst_root = Path(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0

    for path in src_root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in exts:
            continue

        # Expecting structure: cropped_out/<shape>/<thickness>/<filename>
        rel = path.relative_to(src_root)
        parts = rel.parts

        shape = parts[0] if len(parts) >= 3 else "unknownShape"
        thickness = parts[1] if len(parts) >= 3 else "unknownThk"

        # Keep original filename (so the force token like 1p2n remains)
        orig_name = path.stem  # without extension
        ext = path.suffix.lower()

        # Create a unique name. Include a short hash from the relative path to avoid collisions.
        rel_str = str(rel).replace(os.sep, "/")
        short_id = f"{abs(hash(rel_str)) % 10**10:010d}"  # stable within a run

        new_name = f"{shape}_{thickness}_{orig_name}__{short_id}{ext}"
        dst_path = dst_root / new_name

        # Safety: if a collision still happens, append an incrementing counter
        if dst_path.exists():
            i = 1
            while True:
                alt = dst_root / f"{shape}_{thickness}_{orig_name}__{short_id}_{i}{ext}"
                if not alt.exists():
                    dst_path = alt
                    break
                i += 1

        shutil.copy2(path, dst_path)
        copied += 1

    print(f"Done. Copied: {copied}, Skipped (non-images): {skipped}")
    print(f"Output folder: {dst_root.resolve()}")

if __name__ == "__main__":
    flatten_and_copy_images(
        src_root="cropped_out3",
        dst_root="all_images_flat3",
    )
