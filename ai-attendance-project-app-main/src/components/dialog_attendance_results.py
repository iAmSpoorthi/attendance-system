
import streamlit as st
import pandas as pd

from src.database.db import create_attendance


def show_attendance_result(df, logs):

    st.write('Please review attendance before confirming.')

    st.dataframe(
        df,
        hide_index=True,
        width='stretch'
    )

    st.divider()

    col1, col2 = st.columns(2)

    # DISCARD ATTENDANCE
    with col1:
        if st.button(
            'Discard',
            width='stretch',
            type='secondary'
        ):
            st.session_state.voice_attendance_results = None
            st.session_state.attendance_images = []
            st.rerun()

    # CONFIRM AND SAVE ATTENDANCE
    with col2:
        if st.button(
            'Confirm & Save',
            width='stretch',
            type='primary'
        ):

            if not logs:
                st.error('No attendance records found to save.')
                return

            try:
                saved_records = create_attendance(logs)

                if not saved_records:
                    st.error(
                        'Supabase did not return inserted attendance records.'
                    )
                    return

                st.success(
                    f'Attendance saved successfully! '
                    f'{len(saved_records)} records inserted into Supabase.'
                )

                st.session_state.attendance_images = []
                st.session_state.voice_attendance_results = None

            except Exception as e:
                st.error('Attendance could not be saved to Supabase.')
                st.error(f'Error details: {str(e)}')
                st.exception(e)


@st.dialog("Attendance Reports")
def attendance_result_dialog(df, logs):
    show_attendance_result(df, logs)
