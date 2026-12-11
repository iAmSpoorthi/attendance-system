
import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from src.ui.base_layout import (
    style_background_dashboard,
    style_base_layout,
)

from src.components.header import header_dashboard
from src.components.footer import footer_dashboard
from src.components.subject_card import subject_card

from src.database.db import (
    check_teacher_exists,
    create_teacher,
    teacher_login,
    get_teacher_subjects,
)

from src.database.config import supabase

from src.components.dialog_create_subject import create_subject_dialog
from src.components.dialog_share_subject import share_subject_dialog
from src.components.dialog_add_photo import add_photos_dialog
from src.components.dialog_attendance_results import attendance_result_dialog
from src.components.dialog_voice_attendance import voice_attendance_dialog

from src.pipelines.face_pipeline import predict_attendance


# ==========================================================
# TEACHER SCREEN
# ==========================================================

def teacher_screen():

    style_background_dashboard()
    style_base_layout()

    if "teacher_data" in st.session_state:
        teacher_dashboard()

    elif (
        'teacher_login_type' not in st.session_state
        or st.session_state.teacher_login_type == "login"
    ):
        teacher_screen_login()

    elif st.session_state.teacher_login_type == "register":
        teacher_screen_register()


# ==========================================================
# TEACHER DASHBOARD
# ==========================================================

def teacher_dashboard():

    teacher_data = st.session_state.teacher_data

    c1, c2 = st.columns(
        2,
        vertical_alignment='center',
        gap='xxlarge'
    )

    with c1:
        header_dashboard()

    with c2:
        st.subheader(f"Welcome, {teacher_data['name']}")

        if st.button(
            "Logout",
            type='secondary',
            key='loginbackbtn',
            shortcut="control+backspace"
        ):
            st.session_state['is_logged_in'] = False
            del st.session_state.teacher_data
            st.rerun()

    st.space()

    if "current_teacher_tab" not in st.session_state:
        st.session_state.current_teacher_tab = 'take_attendance'

    tab1, tab2, tab3 = st.columns(3)

    with tab1:
        type1 = (
            "primary"
            if st.session_state.current_teacher_tab == 'take_attendance'
            else "tertiary"
        )

        if st.button(
            'Take Attendance',
            type=type1,
            width='stretch',
            icon=':material/ar_on_you:'
        ):
            st.session_state.current_teacher_tab = 'take_attendance'
            st.rerun()

    with tab2:
        type2 = (
            "primary"
            if st.session_state.current_teacher_tab == 'manage_subjects'
            else "tertiary"
        )

        if st.button(
            'Manage Subjects',
            type=type2,
            width='stretch',
            icon=':material/book_ribbon:'
        ):
            st.session_state.current_teacher_tab = 'manage_subjects'
            st.rerun()

    with tab3:
        type3 = (
            "primary"
            if st.session_state.current_teacher_tab == 'attendance_records'
            else "tertiary"
        )

        if st.button(
            'Attendance Records',
            type=type3,
            width='stretch',
            icon=':material/cards_stack:'
        ):
            st.session_state.current_teacher_tab = 'attendance_records'
            st.rerun()

    st.divider()

    if st.session_state.current_teacher_tab == "take_attendance":
        teacher_tab_take_attendance()

    if st.session_state.current_teacher_tab == "manage_subjects":
        teacher_tab_manage_subjects()

    if st.session_state.current_teacher_tab == "attendance_records":
        teacher_tab_attendance_records()

    footer_dashboard()


# ==========================================================
# TAKE ATTENDANCE
# ==========================================================

def teacher_tab_take_attendance():

    teacher_id = st.session_state.teacher_data['teacher_id']

    st.header('Take AI Attendance')

    if 'attendance_images' not in st.session_state:
        st.session_state.attendance_images = []

    subjects = get_teacher_subjects(teacher_id)

    if not subjects:
        st.warning(
            'You havent created any subjects yet! '
            'Please create one to begin!'
        )
        return

    subject_options = {
        f"{s['name']} - {s['subject_code']}": s['subject_id']
        for s in subjects
    }

    col1, col2 = st.columns(
        [3, 1],
        vertical_alignment='bottom'
    )

    with col1:
        selected_subject_label = st.selectbox(
            'Select Subject',
            options=list(subject_options.keys())
        )

    with col2:
        if st.button(
            'Add Photos',
            type='primary',
            icon=':material/photo_prints:',
            width='stretch'
        ):
            add_photos_dialog()

    selected_subject_id = subject_options[selected_subject_label]

    st.divider()

    if st.session_state.attendance_images:

        st.header('Added Photos')

        gallery_cols = st.columns(4)

        for idx, img in enumerate(
            st.session_state.attendance_images
        ):
            with gallery_cols[idx % 4]:
                st.image(
                    img,
                    width='stretch',
                    caption=f'Photo {idx + 1}'
                )

    has_photos = bool(st.session_state.attendance_images)

    c1, c2, c3 = st.columns(3)

    with c1:

        if st.button(
            'Clear all photos',
            width='stretch',
            type='tertiary',
            icon=':material/delete:',
            disabled=not has_photos
        ):
            st.session_state.attendance_images = []
            st.rerun()

    with c2:

        if st.button(
            'Run Face Analysis',
            width='stretch',
            type='secondary',
            icon=':material/analytics:',
            disabled=not has_photos
        ):

            with st.spinner(
                'Deep scanning classroom photos...'
            ):

                all_detected_ids = {}

                for idx, img in enumerate(
                    st.session_state.attendance_images
                ):

                    img_np = np.array(img.convert('RGB'))

                    detected, _, _ = predict_attendance(img_np)

                    if detected:
                        for sid in detected.keys():

                            student_id = int(sid)

                            all_detected_ids.setdefault(
                                student_id, []
                            ).append(f"Photo {idx + 1}")

                enrolled_res = (
                    supabase.table('subject_students')
                    .select("*, students(*)")
                    .eq('subject_id', selected_subject_id)
                    .execute()
                )

                enrolled_students = enrolled_res.data

                if not enrolled_students:
                    st.warning(
                        'No students enrolled in this course'
                    )

                else:

                    results = []
                    attendance_to_log = []

                    current_timestamp = datetime.now().strftime(
                        "%Y-%m-%dT%H:%M:%S"
                    )

                    for node in enrolled_students:

                        student = node['students']

                        sources = all_detected_ids.get(
                            int(student['student_id']),
                            []
                        )

                        is_present = len(sources) > 0

                        results.append({
                            "Name": student['name'],
                            "ID": student['student_id'],
                            "Source": (
                                ", ".join(sources)
                                if is_present else "-"
                            ),
                            "Status": (
                                "✅ Present"
                                if is_present else "❌ Absent"
                            )
                        })

                        attendance_to_log.append({
                            'student_id': student['student_id'],
                            'subject_id': selected_subject_id,
                            'timestamp': current_timestamp,
                            'is_present': bool(is_present)
                        })

                    attendance_result_dialog(
                        pd.DataFrame(results),
                        attendance_to_log
                    )

    with c3:

        if st.button(
            'Use Voice Attendance',
            type='primary',
            width='stretch',
            icon=':material/mic:'
        ):
            voice_attendance_dialog(selected_subject_id)


# ==========================================================
# MANAGE SUBJECTS
# ==========================================================

def teacher_tab_manage_subjects():

    teacher_id = st.session_state.teacher_data['teacher_id']

    col1, col2 = st.columns(2)

    with col1:
        st.header(
            'Manage Subjects',
            width='stretch'
        )

    with col2:
        if st.button(
            'Create New Subject',
            width='stretch'
        ):
            create_subject_dialog(teacher_id)

    subjects = get_teacher_subjects(teacher_id)

    if subjects:

        for sub in subjects:

            stats = [
                ("🫂", "Students", sub['total_students']),
                ("🕰️", "Classes", sub['total_classes']),
            ]

            def share_btn(subject=sub):

                if st.button(
                    f"Share Code: {subject['name']}",
                    key=f"share_{subject['subject_code']}",
                    icon=":material/share:"
                ):
                    share_subject_dialog(
                        subject['name'],
                        subject['subject_code']
                    )

                st.space()

            subject_card(
                name=sub['name'],
                code=sub['subject_code'],
                section=sub['section'],
                stats=stats,
                footer_callback=share_btn
            )

    else:
        st.info("NO SUBJECTS FOUND. CREATE ONE ABOVE")


# ==========================================================
# ATTENDANCE RECORDS + EXCEL DOWNLOAD
# ==========================================================

def teacher_tab_attendance_records():

    st.header('Attendance Records')

    teacher_id = st.session_state.teacher_data['teacher_id']

    try:

        response = (
            supabase.table('attendance_logos')
            .select('*, subjects!inner(*), students(*)')
            .eq('subjects.teacher_id', teacher_id)
            .execute()
        )

        records = response.data or []

    except Exception as exc:

        st.error(
            f'Unable to load attendance records: {exc}'
        )
        return

    if not records:

        st.info('No attendance records found yet.')
        return

    sessions = {}

    # Group attendance by subject and session timestamp
    for record in records:

        timestamp = record.get('timestamp')
        subject = record.get('subjects') or {}
        student = record.get('students') or {}

        if isinstance(student, list):
            student = student[0] if student else {}

        if timestamp:

            try:

                parsed_time = datetime.fromisoformat(
                    str(timestamp).replace('Z', '+00:00')
                )

                parsed_time = parsed_time.replace(
                    microsecond=0
                )

                session_time = parsed_time.isoformat()

                display_time = parsed_time.strftime(
                    '%Y-%m-%d %I:%M %p'
                )

                date_value = parsed_time.strftime(
                    '%Y-%m-%d'
                )

                time_value = parsed_time.strftime(
                    '%I:%M %p'
                )

            except (TypeError, ValueError):

                session_time = str(timestamp).split('.')[0]
                display_time = str(timestamp)
                date_value = display_time
                time_value = ''

        else:

            session_time = (
                f"missing-time-{record.get('id', '')}"
            )

            display_time = 'Unknown time'
            date_value = 'Unknown'
            time_value = ''

        subject_id = record.get(
            'subject_id',
            subject.get('subject_id', '')
        )

        session_key = (
            str(subject_id),
            session_time
        )

        if session_key not in sessions:

            sessions[session_key] = {
                'Time': display_time,
                'Date': date_value,
                'Clock Time': time_value,
                'Subject': subject.get(
                    'name',
                    'Unknown subject'
                ),
                'Subject Code': subject.get(
                    'subject_code',
                    ''
                ),
                'students': {}
            }

        student_id = record.get('student_id')

        is_present = record.get('is_present') is True

        sessions[session_key]['students'][
            str(student_id)
        ] = {
            'id': student_id,
            'name': (
                student.get('name')
                or f"Student ID {student_id}"
            ),
            'is_present': is_present
        }

    # Latest sessions first
    ordered_sessions = sorted(
        sessions.items(),
        key=lambda item: item[0][1],
        reverse=True
    )

    # ======================================================
    # PREPARE EXCEL FILE
    # ======================================================

    summary_rows = []
    detailed_rows = []

    for _, session in ordered_sessions:

        student_rows = list(
            session['students'].values()
        )

        present_students = sorted(
            (
                s for s in student_rows
                if s['is_present']
            ),
            key=lambda s: s['name'].lower()
        )

        present_count = len(present_students)
        total_count = len(student_rows)
        absent_count = total_count - present_count

        summary_rows.append({
            'Date': session['Date'],
            'Time': session['Clock Time'],
            'Subject': session['Subject'],
            'Subject Code': session['Subject Code'],
            'Present Count': present_count,
            'Absent Count': absent_count,
            'Total Students': total_count,
            'Present Student Names': ', '.join(
                s['name'] for s in present_students
            )
        })

        # Every student receives a separate Excel row
        for student in sorted(
            student_rows,
            key=lambda s: s['name'].lower()
        ):

            detailed_rows.append({
                'Date': session['Date'],
                'Time': session['Clock Time'],
                'Subject': session['Subject'],
                'Subject Code': session['Subject Code'],
                'Student ID': student['id'],
                'Student Name': student['name'],
                'Attendance Status': (
                    'Present'
                    if student['is_present']
                    else 'Absent'
                )
            })

    summary_df = pd.DataFrame(summary_rows)
    details_df = pd.DataFrame(detailed_rows)

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine='openpyxl'
    ) as writer:

        summary_df.to_excel(
            writer,
            index=False,
            sheet_name='Session Summary'
        )

        details_df.to_excel(
            writer,
            index=False,
            sheet_name='Student Attendance'
        )

        # Make Excel columns easier to read
        for sheet in writer.book.worksheets:

            sheet.freeze_panes = 'A2'
            sheet.auto_filter.ref = sheet.dimensions

            for column_cells in sheet.columns:

                column_letter = column_cells[0].column_letter

                max_length = max(
                    len(str(cell.value or ''))
                    for cell in column_cells
                )

                sheet.column_dimensions[
                    column_letter
                ].width = min(
                    max(max_length + 3, 14),
                    55
                )

    excel_buffer.seek(0)

    st.download_button(
        label='Download Attendance Excel',
        data=excel_buffer.getvalue(),
        file_name=(
            'Attendance_Records_'
            + datetime.now().strftime(
                '%Y%m%d_%H%M%S'
            )
            + '.xlsx'
        ),
        mime=(
            'application/vnd.openxmlformats-officedocument.'
            'spreadsheetml.sheet'
        ),
        type='primary',
        icon=':material/download:',
        width='stretch'
    )

    st.divider()

    # ======================================================
    # DISPLAY EXPANDABLE ATTENDANCE SESSIONS ONLY
    # ======================================================

    st.subheader('Present Students by Session')

    for _, session in ordered_sessions:

        student_rows = list(
            session['students'].values()
        )

        present_students = sorted(
            (
                s for s in student_rows
                if s['is_present']
            ),
            key=lambda s: s['name'].lower()
        )

        present_count = len(present_students)
        total_count = len(student_rows)

        label = (
            f"{session['Time']} | "
            f"{session['Subject']} "
            f"({present_count}/{total_count} present)"
        )

        with st.expander(label):

            st.write(
                f"**Date:** {session['Date']}"
            )

            st.write(
                f"**Time:** {session['Clock Time']}"
            )

            st.write(
                f"**Subject:** {session['Subject']}"
            )

            st.write(
                f"**Present:** {present_count} / {total_count}"
            )

            st.divider()

            if present_students:

                st.write('**Present students:**')

                for index, student in enumerate(
                    present_students,
                    start=1
                ):

                    st.write(
                        f"{index}. {student['name']}"
                    )

            else:

                st.info(
                    'No students were marked present '
                    'in this session.'
                )


# ==========================================================
# TEACHER LOGIN
# ==========================================================

def login_teacher(username, password):

    if not username or not password:
        return False

    teacher = teacher_login(
        username,
        password
    )

    if teacher:

        st.session_state.user_role = 'teacher'
        st.session_state.teacher_data = teacher
        st.session_state.is_logged_in = True

        return True

    return False


def teacher_screen_login():

    c1, c2 = st.columns(
        2,
        vertical_alignment='center',
        gap='xxlarge'
    )

    with c1:
        header_dashboard()

    with c2:

        if st.button(
            "Go back to Home",
            type='secondary',
            key='loginbackbtn',
            shortcut="control+backspace"
        ):

            st.session_state['login_type'] = None
            st.rerun()

    st.header(
        'Login using password',
        text_alignment='center'
    )

    st.space()
    st.space()

    teacher_username = st.text_input(
        "Enter username",
        placeholder='ananyaroy'
    )

    teacher_pass = st.text_input(
        "Enter password",
        type='password',
        placeholder="Enter password"
    )

    st.divider()

    btnc1, btnc2 = st.columns(2)

    with btnc1:

        if st.button(
            'Login',
            icon=':material/passkey:',
            shortcut='control+enter',
            width='stretch'
        ):

            if login_teacher(
                teacher_username,
                teacher_pass
            ):

                st.toast(
                    "welcome back!",
                    icon="👋"
                )

                import time
                time.sleep(1)
                st.rerun()

            else:

                st.error(
                    "Invalid username and password combo"
                )

    with btnc2:

        if st.button(
            'Register Instead',
            type="primary",
            icon=':material/passkey:',
            width='stretch'
        ):

            st.session_state.teacher_login_type = 'register'

    footer_dashboard()


# ==========================================================
# TEACHER REGISTRATION
# ==========================================================

def register_teacher(
    teacher_username,
    teacher_name,
    teacher_pass,
    teacher_pass_confirm
):

    if (
        not teacher_username
        or not teacher_name
        or not teacher_pass
    ):

        return False, "All Fields are required!"

    if check_teacher_exists(teacher_username):

        return False, "Username already taken"

    if teacher_pass != teacher_pass_confirm:

        return False, "Password doesn't match"

    try:

        create_teacher(
            teacher_username,
            teacher_pass,
            teacher_name
        )

        return True, "Sucessfully Created! Login Now"

    except Exception:

        return False, "Unexpected Error!"


def teacher_screen_register():

    c1, c2 = st.columns(
        2,
        vertical_alignment='center',
        gap='xxlarge'
    )

    with c1:
        header_dashboard()

    with c2:

        if st.button(
            "Go back to Home",
            type='secondary',
            key='loginbackbtn',
            shortcut="control+backspace"
        ):

            st.session_state['login_type'] = None
            st.rerun()

    st.header(
        'Register your teacher profile'
    )

    st.space()
    st.space()

    teacher_username = st.text_input(
        "Enter username",
        placeholder='ananyaroy'
    )

    teacher_name = st.text_input(
        "Enter name",
        placeholder='Ananya Roy'
    )

    teacher_pass = st.text_input(
        "Enter password",
        type='password',
        placeholder="Enter password"
    )

    teacher_pass_confirm = st.text_input(
        "Confirm your password",
        type='password',
        placeholder="Enter password"
    )

    st.divider()

    btnc1, btnc2 = st.columns(2)

    with btnc1:

        if st.button(
            'Register now',
            icon=':material/passkey:',
            shortcut='control+enter',
            width='stretch'
        ):

            success, message = register_teacher(
                teacher_username,
                teacher_name,
                teacher_pass,
                teacher_pass_confirm
            )

            if success:

                st.success(message)

                import time
                time.sleep(2)

                st.session_state.teacher_login_type = "login"
                st.rerun()

            else:

                st.error(message)

    with btnc2:

        if st.button(
            'Login Instead',
            type="primary",
            icon=':material/passkey:',
            width='stretch'
        ):

            st.session_state.teacher_login_type = 'login'

    footer_dashboard()
