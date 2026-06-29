from pathlib import Path
import shutil

import kagglehub
from kagglehub.exceptions import KaggleApiHTTPError, UnauthenticatedError


COMPETITION = "tpu-getting-started"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    try:
        cache_path = Path(kagglehub.competition_download(COMPETITION))
    except UnauthenticatedError as exc:
        raise SystemExit(
            "KaggleHub is not authenticated yet.\n\n"
            "Fix:\n"
            "1. Download your Kaggle API token from Kaggle > Account > Create API Token.\n"
            "2. Save it as ~/.kaggle/kaggle.json.\n"
            "3. Run: chmod 600 ~/.kaggle/kaggle.json\n"
            "4. Accept the competition rules on the Kaggle competition page.\n"
            "5. Run this script again."
        ) from exc
    except KaggleApiHTTPError as exc:
        raise SystemExit(
            "KaggleHub could not download the competition files. "
            "Check that you accepted the competition rules and that your Kaggle token is valid."
        ) from exc
    target_path = DATA_DIR / COMPETITION

    if target_path.exists():
        print(f"Data already linked/copied at: {target_path}")
    else:
        try:
            target_path.symlink_to(cache_path, target_is_directory=True)
            print(f"Linked competition files to: {target_path}")
        except OSError:
            shutil.copytree(cache_path, target_path)
            print(f"Copied competition files to: {target_path}")

    print(f"KaggleHub cache path: {cache_path}")
    print(f"Project data path: {target_path}")


if __name__ == "__main__":
    main()
