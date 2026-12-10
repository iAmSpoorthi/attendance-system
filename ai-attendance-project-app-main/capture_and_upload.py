"""Send a webcam photo or listen for capture requests from AttendIQ."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import UUID, uuid4


CONFIG_FILE = Path.home() / ".config" / "attendiq" / "pi-camera.json"
BUCKET = "attendiq-pi-photos"
CAPTURE_REQUESTS = "attendiq_pi_capture_requests"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
POLL_SECONDS = 2


class CameraSession:
    def __init__(self, settings):
        self.url = settings["url"].rstrip("/")
        parsed = urlsplit(self.url)
        if (
            parsed.scheme != "https" or not parsed.hostname
            or parsed.path or parsed.query or parsed.fragment
        ):
            raise ValueError("Use your HTTPS Supabase project URL without an extra path.")

        self.key = settings["publishable_key"]
        if not self.key.startswith("sb_publishable_"):
            raise ValueError("Use the project's sb_publishable_ key on the Pi.")

        self.credentials = json.dumps(
            {"email": settings["email"], "password": settings["password"]}
        ).encode()
        self.user_id = None
        self.access_token = None

    def authenticate(self):
        request = Request(
            f"{self.url}/auth/v1/token?grant_type=password",
            data=self.credentials,
            headers={"apikey": self.key, "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=20) as response:
                auth = json.load(response)
        except HTTPError as error:
            raise ValueError(f"Camera account sign-in failed (HTTP {error.code}).") from error

        self.user_id = str(UUID(auth["user"]["id"]))
        self.access_token = auth["access_token"]

    def request(self, path, data, *, method="POST", content_type="application/json", timeout=10):
        for attempt in range(2):
            if self.access_token is None:
                self.authenticate()
            request = Request(
                self.url + path,
                data=data,
                method=method,
                headers={
                    "apikey": self.key,
                    "Authorization": f"Bearer {self.access_token}",
                    "Content-Type": content_type,
                },
            )
            try:
                with urlopen(request, timeout=timeout) as response:
                    return response.read()
            except HTTPError as error:
                if error.code != 401 or attempt == 1:
                    raise
                self.access_token = None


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


def send_photo(path, session, photo_id):
    with path.open("rb") as image:
        photo = image.read(MAX_IMAGE_BYTES + 1)
    if len(photo) > MAX_IMAGE_BYTES or not photo.startswith(b"\xff\xd8\xff"):
        raise ValueError("Choose a JPEG photo no larger than 5 MB.")

    if session.user_id is None:
        session.authenticate()

    object_path = f"{session.user_id}/{photo_id}.jpg"
    try:
        session.request(
            f"/storage/v1/object/{BUCKET}/{object_path}",
            photo,
            content_type="image/jpeg",
            timeout=30,
        )
    except HTTPError as error:
        raise ValueError(
            f"Supabase Storage rejected the photo (HTTP {error.code}). Check the bucket and policies."
        ) from error

    return object_path


def complete_capture_request(session, args, request_id):
    try:
        with photo_file(args) as path:
            object_path = send_photo(path, session, request_id)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Capture {request_id} failed: {error}", file=sys.stderr)
        status = "failed"
    else:
        print(f"Photo sent to AttendIQ: {object_path}")
        status = "ready"

    update_path = f"/rest/v1/{CAPTURE_REQUESTS}?id=eq.{request_id}&status=eq.capturing"
    data = json.dumps({"status": status}).encode()
    for attempt in range(3):
        try:
            session.request(update_path, data, method="PATCH")
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            sleep(2)


def watch_capture_requests(session, args):
    print(f"Waiting for AttendIQ capture requests on {args.device}")
    while True:
        try:
            requests = json.loads(
                session.request("/rest/v1/rpc/claim_attendiq_pi_capture", b"{}")
            )
            if requests:
                request_id = UUID(requests[0]["id"])
                complete_capture_request(session, args, request_id)
                continue
        except HTTPError as error:
            print(f"Capture request API returned HTTP {error.code}.", file=sys.stderr)
            sleep(5)
        except (OSError, ValueError) as error:
            print(f"Capture listener error: {error}", file=sys.stderr)
            sleep(5)
        sleep(POLL_SECONDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--image", type=Path, help="Send an existing JPEG instead of taking a new photo.")
    mode.add_argument("--watch", action="store_true", help="Listen for new capture requests from AttendIQ.")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--resolution", default="640x480")
    args = parser.parse_args()

    try:
        settings = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        session = CameraSession(settings)
        if args.watch:
            watch_capture_requests(session, args)
        else:
            with photo_file(args) as path:
                object_path = send_photo(path, session, uuid4())
            print(f"Photo sent to AttendIQ: {object_path}")
    except KeyboardInterrupt:
        return 0
    except (KeyError, TypeError):
        print(f"Check the url, publishable_key, email and password in {CONFIG_FILE}.", file=sys.stderr)
        return 1
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Photo send failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
