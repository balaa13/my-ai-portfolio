import math
import os
from io import BytesIO, StringIO

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq


load_dotenv()

REQUIRED_COLUMNS = [
    "student_id",
    "section",
    "subject",
    "classes_held",
    "classes_attended",
    "remaining_classes",
]
NUMERIC_COLUMNS = ["classes_held", "classes_attended", "remaining_classes"]
TARGET_ATTENDANCE = 0.75
GROQ_MODEL = "llama-3.3-70b-versatile"

st.set_page_config(page_title="Attendance Monitor", page_icon="📊", layout="wide")


def validate_and_analyze(uploaded_file) -> pd.DataFrame:
    try:
        raw_df = pd.read_csv(uploaded_file)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Could not read this CSV file: {exc}") from exc

    if raw_df.empty:
        raise ValueError("The uploaded CSV is empty. Add student records and try again.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in raw_df.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing_columns)
        )

    df = raw_df[REQUIRED_COLUMNS].copy()
    for column in ["student_id", "section", "subject"]:
        df[column] = df[column].astype("string").str.strip()
        if df[column].isna().any() or df[column].eq("").any():
            raise ValueError(f"Column '{column}' contains a blank value.")

    if df["student_id"].duplicated().any():
        duplicates = df.loc[df["student_id"].duplicated(), "student_id"].tolist()
        raise ValueError(
            "Student IDs must be unique. Duplicate IDs: " + ", ".join(duplicates[:10])
        )

    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f"Column '{column}' must contain whole numbers only.")
        df[column] = values.astype("int64")

    invalid_rows = df[
        (df["classes_held"] <= 0)
        | (df["classes_attended"] < 0)
        | (df["classes_attended"] > df["classes_held"])
        | (df["remaining_classes"] < 0)
    ]
    if not invalid_rows.empty:
        ids = ", ".join(invalid_rows["student_id"].astype(str).head(10))
        raise ValueError(
            "Attendance counts are invalid for these student(s): "
            f"{ids}. Held classes must be positive, attended classes must be between "
            "zero and classes held, and remaining classes cannot be negative."
        )

    df["attendance_pct"] = df["classes_attended"] / df["classes_held"] * 100
    df["total_classes"] = df["classes_held"] + df["remaining_classes"]
    df["classes_needed_for_75"] = (
        (3 * df["total_classes"] + 3) // 4 - df["classes_attended"]
    ).clip(lower=0)
    df["max_final_attendance_pct"] = (
        (df["classes_attended"] + df["remaining_classes"])
        / df["total_classes"]
        * 100
    )
    df["at_risk"] = df["attendance_pct"] < TARGET_ATTENDANCE * 100
    df["risk_status"] = "On track"
    df.loc[df["at_risk"], "risk_status"] = "Recoverable"
    df.loc[
        df["at_risk"] & (df["classes_needed_for_75"] > df["remaining_classes"]),
        "risk_status",
    ] = "Not recoverable"
    df["shortfall_percentage_points"] = (
        TARGET_ATTENDANCE * 100 - df["attendance_pct"]
    ).clip(lower=0)
    return df


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "PASTE_YOUR_GROQ_API_KEY_HERE":
        raise RuntimeError(
            "Groq is not configured. Add your key to the GROQ_API_KEY setting in "
            "the .env file, then restart Streamlit."
        )
    return Groq(api_key=api_key)


def generate_with_groq(prompt: str) -> str:
    response = get_groq_client().chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful academic communications assistant. Use only "
                    "the supplied facts. Never invent student details, promises, "
                    "policies, or numbers. Preserve all supplied numeric facts."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=500,
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Groq returned an empty response. Please try again.")
    return content.strip()


def student_facts(student: pd.Series) -> str:
    return (
        f"Student ID: {student['student_id']}; section: {student['section']}; "
        f"subject: {student['subject']}. Current attendance: "
        f"{student['attendance_pct']:.2f}% "
        f"({student['classes_attended']} of {student['classes_held']} classes). "
        f"Shortfall from the 75% target: "
        f"{student['shortfall_percentage_points']:.2f} percentage points. "
        f"To finish at 75%, the student must attend "
        f"{student['classes_needed_for_75']} of the "
        f"{student['remaining_classes']} remaining classes."
    )


def recovery_path(student: pd.Series) -> str:
    needed = int(student["classes_needed_for_75"])
    remaining = int(student["remaining_classes"])
    if student["risk_status"] == "Not recoverable":
        return (
            f"Even with attendance at every remaining class, the maximum final "
            f"attendance is {student['max_final_attendance_pct']:.2f}%. Reaching "
            f"75% would require {needed} classes, but only {remaining} remain. "
            "The student should contact the academic advisor/HOD promptly to discuss "
            "available support."
        )
    return (
        f"Attend at least {needed} of the {remaining} remaining classes to reach "
        "75% by the end of the term."
    )


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


st.title("Student Attendance Monitor")
st.caption("Upload attendance data to assess the 75% attendance threshold.")

uploaded_file = st.file_uploader("Upload an attendance CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file to begin. Required columns are shown below.")
    st.code(", ".join(REQUIRED_COLUMNS))
    st.stop()

try:
    analysis = validate_and_analyze(uploaded_file)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

st.subheader("Uploaded data preview")
st.dataframe(analysis[REQUIRED_COLUMNS].head(20), use_container_width=True)

at_risk = analysis[analysis["at_risk"]].copy()
recoverable_count = int((at_risk["risk_status"] == "Recoverable").sum())
not_recoverable_count = int((at_risk["risk_status"] == "Not recoverable").sum())

metric_columns = st.columns(4)
metric_columns[0].metric("Students", len(analysis))
metric_columns[1].metric("At risk (<75%)", len(at_risk))
metric_columns[2].metric("Recoverable", recoverable_count)
metric_columns[3].metric("Not recoverable", not_recoverable_count)

st.subheader("At-risk students")
if at_risk.empty:
    st.success("No students are currently below the 75% attendance threshold.")
else:
    visible_columns = [
        "student_id",
        "section",
        "subject",
        "classes_attended",
        "classes_held",
        "attendance_pct",
        "classes_needed_for_75",
        "remaining_classes",
        "max_final_attendance_pct",
        "risk_status",
    ]
    display_at_risk = at_risk[visible_columns].rename(
        columns={
            "attendance_pct": "attendance_percent",
            "classes_needed_for_75": "classes_needed_to_reach_75",
            "max_final_attendance_pct": "maximum_final_attendance_percent",
        }
    )
    st.dataframe(
        display_at_risk.style.format(
            {
                "attendance_percent": "{:.2f}%",
                "maximum_final_attendance_percent": "{:.2f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

st.download_button(
    "Download at-risk CSV",
    data=to_csv_bytes(
        at_risk[
            [
                "student_id",
                "section",
                "subject",
                "classes_attended",
                "classes_held",
                "remaining_classes",
                "attendance_pct",
                "shortfall_percentage_points",
                "classes_needed_for_75",
                "max_final_attendance_pct",
                "risk_status",
            ]
        ]
    ),
    file_name="at_risk_students.csv",
    mime="text/csv",
)
st.download_button(
    "Download full analysis CSV",
    data=to_csv_bytes(analysis),
    file_name="attendance_analysis.csv",
    mime="text/csv",
)

st.subheader("AI message drafts")
if at_risk.empty:
    st.caption("Message drafts are available for students currently below 75%.")
else:
    student_ids = at_risk["student_id"].astype(str).tolist()
    selected_id = st.selectbox("Select an at-risk student", student_ids)
    student = at_risk.loc[at_risk["student_id"].astype(str) == selected_id].iloc[0]
    facts = student_facts(student)
    st.markdown("**Verified attendance facts**")
    st.write(facts)
    st.info(recovery_path(student))

    message_kind = st.radio(
        "Draft type",
        ["Student alert", "Parent message"],
        horizontal=True,
    )
    if st.button("Generate message with Groq", type="primary"):
        tone = (
            "Write a supportive, direct message addressed to the student."
            if message_kind == "Student alert"
            else "Write a formal, respectful message addressed to the student's parent or guardian."
        )
        prompt = (
            f"{tone} Draft a concise attendance message in 2-4 sentences. "
            "State the current attendance, exact percentage-point shortfall from "
            "75%, and the recovery path. For a not-recoverable student, clearly say "
            "that the threshold cannot be reached by attending all remaining classes "
            "and recommend promptly contacting the academic advisor/HOD. Do not "
            "include a greeting requiring a name. Facts:\n"
            f"{facts}\nRecovery path: {recovery_path(student)}"
        )
        try:
            st.session_state["generated_message"] = generate_with_groq(prompt)
            st.session_state["generated_message_id"] = selected_id
            st.session_state["generated_message_kind"] = message_kind
        except Exception as exc:
            st.error(f"Could not generate the message with Groq: {exc}")

    if (
        st.session_state.get("generated_message_id") == selected_id
        and st.session_state.get("generated_message_kind") == message_kind
    ):
        st.markdown("**Message preview**")
        st.write(st.session_state["generated_message"])
        messages_df = pd.DataFrame(
            [
                {
                    "student_id": selected_id,
                    "message_type": message_kind,
                    "attendance_facts": facts,
                    "recovery_path": recovery_path(student),
                    "draft": st.session_state["generated_message"],
                }
            ]
        )
        st.download_button(
            "Download this message as CSV",
            data=to_csv_bytes(messages_df),
            file_name=f"{selected_id}_message_draft.csv",
            mime="text/csv",
        )

st.subheader("HOD section summary")
sections = sorted(analysis["section"].astype(str).unique().tolist())
selected_section = st.selectbox("Select a section", sections)
section_df = analysis[analysis["section"].astype(str) == selected_section]
section_at_risk = section_df[section_df["at_risk"]]
weighted_attendance = (
    section_df["classes_attended"].sum() / section_df["classes_held"].sum() * 100
)
section_facts = (
    f"Section: {selected_section}. Students: {len(section_df)}. "
    f"Weighted attendance: {weighted_attendance:.2f}% "
    f"({section_df['classes_attended'].sum()} attended out of "
    f"{section_df['classes_held'].sum()} held student-classes). "
    f"Below 75%: {len(section_at_risk)}; recoverable: "
    f"{int((section_at_risk['risk_status'] == 'Recoverable').sum())}; "
    f"not recoverable: "
    f"{int((section_at_risk['risk_status'] == 'Not recoverable').sum())}."
)
st.caption(section_facts)
if st.button("Generate HOD summary with Groq"):
    try:
        st.session_state["hod_summary"] = generate_with_groq(
            "Write a concise, formal section-level attendance summary for the HOD "
            "in 2-4 sentences. Report the key figures, identify the scale of the "
            "risk, and suggest appropriate follow-up without inventing policy or "
            f"student-level facts. Use these verified figures: {section_facts}"
        )
        st.session_state["hod_summary_section"] = selected_section
    except Exception as exc:
        st.error(f"Could not generate the HOD summary with Groq: {exc}")

if st.session_state.get("hod_summary_section") == selected_section:
    st.markdown("**HOD summary preview**")
    st.write(st.session_state["hod_summary"])
