from io import BytesIO
import logging

import streamlit as st
from PIL import Image
from supabase import create_client


logger = logging.getLogger(__name__)


def add_latest_pi_photo(settings):
    try:
        client = create_client(st.secrets["SUPABASE_URL"], settings["publishable_key"])
        auth = client.auth.sign_in_with_password(
            {"email": settings["email"], "password": settings["password"]}
        )
        folder = str(auth.user.id)
        bucket = client.storage.from_("attendiq-pi-photos")
        files = bucket.list(
            folder, {"limit": 1, "sortBy": {"column": "created_at", "order": "desc"}}
        )

        if not files:
            st.info("Take and send a photo on the Raspberry Pi first.")
            return

        path = f"{folder}/{files[0]['name']}"
        images = st.session_state.attendance_images
        if any(image.info.get("attendiq_pi_photo") == path for image in images):
            st.info("The latest Raspberry Pi photo is already in Added Photos.")
            return

        with Image.open(BytesIO(bucket.download(path))) as uploaded:
            image = uploaded.convert("RGB")
    except Exception as error:
        logger.warning("Raspberry Pi photo import failed (%s)", type(error).__name__)
        st.error("Could not load the Raspberry Pi photo. Check the camera account and storage settings.")
        return

    image.info["attendiq_pi_photo"] = path
    images.append(image)
    st.toast("Raspberry Pi photo added")
    st.rerun()


@st.dialog("Capture or upload photos")
def add_photos_dialog():

    st.write('Add classroom photos to scan for attendance')

    if 'photo_tab' not in st.session_state:
        st.session_state.photo_tab = 'camera'

    pi_camera = st.secrets.get("pi_camera", {})
    teacher = st.session_state.get("teacher_data", {})
    pi_enabled = bool(teacher) and str(teacher["teacher_id"]) == str(pi_camera.get("teacher_id"))
    if not pi_enabled and st.session_state.photo_tab == "pi":
        st.session_state.photo_tab = "camera"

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
        uploaded_files = st.file_uploader( 'choose image files', type=['jpg', 'png', 'jpeg' ], accept_multiple_files=True, key='dialog_upload')

        if uploaded_files:
            for f in uploaded_files:
                st.session_state.attendance_images.append(Image.open(f))
            
            st.toast('Photo Uploaded Successfully')
            st.rerun()

    if pi_enabled and st.session_state.photo_tab == "pi":
        if st.button("Add latest Pi photo", width="stretch"):
            with st.spinner("Loading photo from the Raspberry Pi..."):
                add_latest_pi_photo(pi_camera)

    st.divider()
    if st.button('Done', type='primary', width='stretch'):
        st.rerun()
