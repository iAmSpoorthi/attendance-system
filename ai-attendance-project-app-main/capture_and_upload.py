"""Take one webcam photo and send it to the private AttendIQ bucket."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import UUID, uuid4


CONFIG_FILE = Path.home() / ".config" / "attendiq" / "pi-camera.json"
BUCKET = "attendiq-pi-photos"
MAX_IMAGE_BYTES = 5 * 1024 * 1024


@contextmanager
def photo_file(args):
    if args.image is not None:
        yield args.image
        return

    with TemporaryDirectory(prefix="attendiq-") as directory:
        path = Path(directory) / "capture.jpg"
        subprocess.run(
            [
                "fswebcam", "-d", args.device, "-r", args.resolution,
                "-S", "10", "--no-banner", str(path),
            ],
            check=True,
            timeout=30,
        )
        yield path


def send_photo(path, settings):
    url = settings["url"].rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("Use your HTTPS Supabase project URL without an extra path.")

    key = settings["publishable_key"]
    if not key.startswith("sb_publishable_"):
        raise ValueError("Use the project's sb_publishable_ key on the Pi.")

    with path.open("rb") as image:
        photo = image.read(MAX_IMAGE_BYTES + 1)
    if len(photo) > MAX_IMAGE_BYTES or not photo.startswith(b"\xff\xd8\xff"):
        raise ValueError("Choose a JPEG photo no larger than 5 MB.")

    login = Request(
        f"{url}/auth/v1/token?grant_type=password",
        data=json.dumps({"email": settings["email"], "password": settings["password"]}).encode(),
        headers={"apikey": key, "Content-Type": "application/json"},
    )
    try:
        with urlopen(login, timeout=20) as response:
            session = json.load(response)
    except HTTPError as error:
        raise ValueError(f"Camera account sign-in failed (HTTP {error.code}).") from error

    folder = UUID(session["user"]["id"])
    object_path = f"{folder}/{uuid4()}.jpg"
    upload = Request(
        f"{url}/storage/v1/object/{BUCKET}/{object_path}",
        data=photo,
        headers={
            "apikey": key,
            "Authorization": f"Bearer {session['access_token']}",
            "Content-Type": "image/jpeg",
        },
    )
    try:
        with urlopen(upload, timeout=30):
            pass
    except HTTPError as error:
        raise ValueError(f"Supabase Storage rejected the photo (HTTP {error.code}). Check the bucket and policies.") from error

    return object_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Send an existing JPEG instead of taking a new photo.")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--resolution", default="640x480")
    args = parser.parse_args()

    try:
        settings = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        with photo_file(args) as path:
            object_path = send_photo(path, settings)
    except (KeyError, TypeError):
        print(f"Check the url, publishable_key, email and password in {CONFIG_FILE}.", file=sys.stderr)
        return 1
    except (OSError, URLError, ValueError, subprocess.SubprocessError) as error:
        print(f"Photo send failed: {error}", file=sys.stderr)
        return 1

    print(f"Photo sent to AttendIQ: {object_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
