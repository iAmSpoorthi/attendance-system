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
                st.warning("Capture request missing. Close this dialog and click Add Photos again.")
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


def add_photos_dialog():
    settings = st.secrets.get("pi_camera", {})
    teacher = st.session_state.get("teacher_data", {})
    pi_enabled = bool(teacher) and str(teacher["teacher_id"]) == str(settings.get("teacher_id"))

    request_id = str(uuid4()) if pi_enabled else None
    if request_id:
        st.session_state.photo_tab = "pi"
    elif st.session_state.get("photo_tab") == "pi":
        st.session_state.photo_tab = "camera"
    _show_photo_dialog(request_id)


@st.dialog("Capture or upload photos")
def _show_photo_dialog(request_id):
    st.write('Add classroom photos to scan for attendance')

    if 'photo_tab' not in st.session_state:
        st.session_state.photo_tab = 'camera'

    pi_enabled = request_id is not None
    pi_camera = st.secrets.get("pi_camera", {})
    if pi_enabled and st.session_state.get("pi_capture_started") != request_id:
        st.session_state.pi_capture_started = request_id
        with st.spinner("Taking a new photo on the Raspberry Pi..."):
            _add_requested_pi_photo(pi_camera, request_id, start_capture=True)

    tabs = st.columns(3 if pi_enabled else 2)

    with tabs[0]:
        type_camera = "primary" if st.session_state.photo_tab == 'camera' else 'tertiary'
        if st.button('Camera', type=type_camera, width='stretch'):
            st.session_state.photo_tab = 'camera'

    with tabs[1]:
        type_upload = "primary" if st.session_state.photo_tab == 'upload' else 'tertiary'
        if st.button('Upload photos', type=type_upload, width='stretch'):
            st.session_state.photo_tab = 'upload'

    if pi_enabled:
        with tabs[2]:
            type_pi = "primary" if st.session_state.photo_tab == "pi" else "tertiary"
            if st.button("Raspberry Pi", type=type_pi, width="stretch"):
                st.session_state.photo_tab = "pi"

    if st.session_state.photo_tab == 'camera':
        cam_photo = st.camera_input('Take Snapshot', key='dialog_cam')
        if cam_photo:
            st.session_state.attendance_images.append(Image.open(cam_photo))
            st.toast('Photo Captured')
            st.rerun()

    if st.session_state.photo_tab == 'upload':
        uploaded_files = st.file_uploader(
            'choose image files', type=['jpg', 'png', 'jpeg'],
            accept_multiple_files=True, key='dialog_upload',
        )

        if uploaded_files:
            for f in uploaded_files:
                st.session_state.attendance_images.append(Image.open(f))
            st.toast('Photo Uploaded Successfully')
            st.rerun()

    if pi_enabled and st.session_state.photo_tab == "pi":
        if st.button("Check requested photo", width="stretch"):
            _add_requested_pi_photo(pi_camera, request_id, start_capture=False)
        if st.button("Add latest Pi photo", width="stretch"):
            with st.spinner("Loading photo from the Raspberry Pi..."):
                add_latest_pi_photo(pi_camera)

    st.divider()
    if st.button('Done', type='primary', width='stretch'):
        st.rerun()
