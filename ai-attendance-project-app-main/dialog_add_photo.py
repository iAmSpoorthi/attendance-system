from io import BytesIO
import logging
from time import monotonic, sleep
from uuid import uuid4

import streamlit as st
from PIL import Image
from supabase import create_client


logger = logging.getLogger(__name__)
PI_PHOTOS = "attendiq-pi-photos"
PI_REQUESTS = "attendiq_pi_capture_requests"
CAPTURE_WAIT_SECONDS = 18


def _pi_client(settings):
    client = create_client(st.secrets["SUPABASE_URL"], settings["publishable_key"])
    auth = client.auth.sign_in_with_password(
        {"email": settings["email"], "password": settings["password"]}
    )
    return client, str(auth.user.id)


def _add_pi_image(bucket, path):
    images = st.session_state.attendance_images
    if any(image.info.get("attendiq_pi_photo") == path for image in images):
        st.info("This Raspberry Pi photo is already in Added Photos.")
        return

    with Image.open(BytesIO(bucket.download(path))) as uploaded:
        image = uploaded.convert("RGB")
    image.info["attendiq_pi_photo"] = path
    images.append(image)
    st.toast("Raspberry Pi photo added")
    st.rerun()


def add_latest_pi_photo(settings):
    try:
        client, folder = _pi_client(settings)
        bucket = client.storage.from_(PI_PHOTOS)
        files = bucket.list(
            folder, {"limit": 1, "sortBy": {"column": "created_at", "order": "desc"}}
        )

        if not files:
            st.info("Take and send a photo on the Raspberry Pi first.")
            return

        _add_pi_image(bucket, f"{folder}/{files[0]['name']}")
    except Exception as error:
        logger.warning("Raspberry Pi photo import failed (%s)", type(error).__name__)
        st.error("Could not load the Raspberry Pi photo. Check the camera account and storage settings.")


def _add_requested_pi_photo(settings, request_id, *, start_capture):
    try:
        client, folder = _pi_client(settings)
        if start_capture:
            client.table(PI_REQUESTS).insert({"id": request_id}).execute()

        deadline = monotonic() + (CAPTURE_WAIT_SECONDS if start_capture else 0)
        while True:
            rows = (
                client.table(PI_REQUESTS)
                .select("status")
                .eq("id", request_id)
                .execute()
                .data
            )
            if not rows:
                st.warning("Capture request missing. Click Capture new Pi photo to send another request.")
                return

            status = rows[0]["status"]
            if status == "ready":
                bucket = client.storage.from_(PI_PHOTOS)
                _add_pi_image(bucket, f"{folder}/{request_id}.jpg")
                return
            if status == "failed":
                st.error("The Raspberry Pi could not take or upload the photo. Check the camera service log.")
                return
            if monotonic() >= deadline:
                break
            sleep(1)

        if status == "pending":
            st.warning("The Pi has not picked up the request. Check that the camera service is running.")
        else:
            st.info("The Pi is still capturing or uploading. Use Check requested photo to try again.")
    except Exception as error:
        logger.warning("Raspberry Pi capture request failed (%s)", type(error).__name__)
        st.error("Could not request the Pi photo. Check the camera account and capture request setup.")


def _add_laptop_photos(files):
    images = []
    try:
        for file in files:
            with Image.open(file) as uploaded:
                images.append(uploaded.convert("RGB"))
    except (OSError, Image.DecompressionBombError):
        st.error("Could not open one of the photos. Choose a valid JPG or PNG image.")
        return

    st.session_state.attendance_images.extend(images)
    st.toast("Laptop photos added")
    st.rerun()


def add_photos_dialog():
    st.session_state.photo_tab = "upload"
    st.session_state.pop("pi_capture_request_id", None)
    _show_photo_dialog()


@st.dialog("Add photos")
def _show_photo_dialog():
    pi_camera = st.secrets.get("pi_camera", {})
    teacher = st.session_state.get("teacher_data", {})
    pi_enabled = bool(teacher) and str(teacher["teacher_id"]) == str(pi_camera.get("teacher_id"))

    tabs = st.columns(3 if pi_enabled else 2)

    with tabs[0]:
        type_upload = "primary" if st.session_state.photo_tab == "upload" else "tertiary"
        if st.button("Upload from laptop", type=type_upload, width="stretch"):
            st.session_state.photo_tab = "upload"

    with tabs[1]:
        type_camera = "primary" if st.session_state.photo_tab == "camera" else "tertiary"
        if st.button("Laptop camera", type=type_camera, width="stretch"):
            st.session_state.photo_tab = "camera"

    if pi_enabled:
        with tabs[2]:
            type_pi = "primary" if st.session_state.photo_tab == "pi" else "tertiary"
            if st.button("Raspberry Pi", type=type_pi, width="stretch"):
                st.session_state.photo_tab = "pi"

    if st.session_state.photo_tab == "camera":
        cam_photo = st.camera_input("Take Snapshot", key="dialog_cam")
        if cam_photo:
            _add_laptop_photos([cam_photo])

    if st.session_state.photo_tab == "upload":
        uploaded_files = st.file_uploader(
            "Choose image files", type=["jpg", "png", "jpeg"],
            accept_multiple_files=True, key="dialog_upload",
        )

        if uploaded_files:
            _add_laptop_photos(uploaded_files)

    if pi_enabled and st.session_state.photo_tab == "pi":
        if st.button("Capture new Pi photo", type="primary", width="stretch"):
            request_id = str(uuid4())
            st.session_state.pi_capture_request_id = request_id
            with st.spinner("Taking a new photo on the Raspberry Pi..."):
                _add_requested_pi_photo(pi_camera, request_id, start_capture=True)

        request_id = st.session_state.get("pi_capture_request_id")
        if request_id and st.button("Check requested photo", width="stretch"):
            _add_requested_pi_photo(pi_camera, request_id, start_capture=False)
        if st.button("Add latest Pi photo", width="stretch"):
            with st.spinner("Loading photo from the Raspberry Pi..."):
                add_latest_pi_photo(pi_camera)

    st.divider()
    if st.button('Done', type='primary', width='stretch'):
        st.rerun()
