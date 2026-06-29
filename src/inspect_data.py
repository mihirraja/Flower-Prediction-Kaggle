from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "tpu-getting-started"


def format_size(path: Path) -> str:
    size = path.stat().st_size
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def main() -> None:
    if not DATA_DIR.exists():
        raise SystemExit(
            f"No data found at {DATA_DIR}. Run `python src/download_data.py` first."
        )

    print(f"Competition data: {DATA_DIR}")
    files = sorted(path for path in DATA_DIR.rglob("*") if path.is_file())

    if not files:
        print("No files found yet.")
        return

    for path in files[:50]:
        rel_path = path.relative_to(DATA_DIR)
        print(f"{rel_path} ({format_size(path)})")

    if len(files) > 50:
        print(f"... and {len(files) - 50} more files")


if __name__ == "__main__":
    main()
