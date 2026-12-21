
from streamlit_autorefresh import st_autorefresh
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import time
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
[data-testid="stMetric"] {
    background: #182230;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #29384a;
}
div.stButton > button {
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODELS AND DATA
# --------------------------------------------------

@st.cache_resource
def load_resources():
    package = joblib.load("final_machine_failure_model.pkl")

    main_model = package["model"]
    threshold = package["threshold"]
    features = package["features"]

    type_model = joblib.load("failure_type_model.pkl")
    dataset = pd.read_csv("ai4i2020.csv")

    return main_model, threshold, features, type_model, dataset


try:
    model, THRESHOLD, FEATURES, type_model, df = load_resources()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.info(
        "Check that both model files and ai4i2020.csv "
        "are in the same folder as app.py."
    )
    st.stop()

# --------------------------------------------------
# FAILURE INFORMATION
# --------------------------------------------------

FAILURE_INFO = {
    "HDF": {
        "name": "Heat Dissipation Failure",
        "recommendation": (
            "Inspect the cooling system, airflow, and heat "
            "dissipation components."
        )
    },
    "PWF": {
        "name": "Power Failure",
        "recommendation": (
            "Inspect motor load, torque, power transmission, "
            "and electrical supply."
        )
    },
    "OSF": {
        "name": "Overstrain Failure",
        "recommendation": (
            "Inspect excessive mechanical loading and tool "
            "condition. Reduce overload where necessary."
        )
    },
    "TWF": {
        "name": "Tool Wear Failure",
        "recommendation": (
            "Inspect tool wear and replace worn tools if necessary."
        )
    }
}

# --------------------------------------------------
# INDUSTRIAL MACHINE CATALOGUE
# --------------------------------------------------

# Sensor lists are suggested starting points. Actual sensors depend on
# machine configuration, manufacturer, operating process, and installation.
MACHINE_PROFILES = {
    "CNC machining center": {
        "description": "Computer-controlled machining with a rotating spindle and cutting tools.",
        "sensors": [
            ("Spindle speed", "rpm"),
            ("Spindle vibration", "mm/s"),
            ("Spindle bearing temperature", "°C"),
            ("Motor current", "A"),
            ("Tool wear", "min"),
            ("Coolant temperature", "°C"),
        ],
    },
    "Injection molding machine": {
        "description": "Plastic processing equipment using injection, clamping, and heating systems.",
        "sensors": [
            ("Injection pressure", "bar"),
            ("Hydraulic pressure", "bar"),
            ("Barrel temperature", "°C"),
            ("Mold temperature", "°C"),
            ("Motor current", "A"),
            ("Cycle time", "s"),
        ],
    },
    "Industrial robot": {
        "description": "Multi-axis robotic equipment used for handling, welding, assembly, or other tasks.",
        "sensors": [
            ("Joint torque", "Nm"),
            ("Joint vibration", "mm/s"),
            ("Motor temperature", "°C"),
            ("Motor current", "A"),
            ("Position error", "mm"),
            ("Operating hours", "h"),
        ],
    },
    "Lathe machine": {
        "description": "Rotating-workpiece machine used for turning and related machining operations.",
        "sensors": [
            ("Spindle speed", "rpm"),
            ("Spindle vibration", "mm/s"),
            ("Cutting force", "N"),
            ("Bearing temperature", "°C"),
            ("Motor current", "A"),
            ("Tool wear", "min"),
        ],
    },
    "Milling machine": {
        "description": "Rotating-cutter machine used to remove material from a workpiece.",
        "sensors": [
            ("Spindle speed", "rpm"),
            ("Spindle vibration", "mm/s"),
            ("Cutting force", "N"),
            ("Bearing temperature", "°C"),
            ("Motor current", "A"),
            ("Tool wear", "min"),
        ],
    },
    "Laser cutting machine": {
        "description": "Thermal cutting system using a focused laser and auxiliary gas/cooling systems.",
        "sensors": [
            ("Laser power", "W"),
            ("Laser source temperature", "°C"),
            ("Cooling water temperature", "°C"),
            ("Assist gas pressure", "bar"),
            ("Chiller flow rate", "L/min"),
            ("Operating hours", "h"),
        ],
    },
    "Automatic packaging machine": {
        "description": "Automated equipment for filling, sealing, wrapping, labeling, or packing products.",
        "sensors": [
            ("Cycle time", "s"),
            ("Motor current", "A"),
            ("Drive temperature", "°C"),
            ("Vibration", "mm/s"),
            ("Pneumatic pressure", "bar"),
            ("Production rate", "units/min"),
        ],
    },
    "Industrial mixer": {
        "description": "Equipment that blends liquids, powders, or other process materials.",
        "sensors": [
            ("Agitator speed", "rpm"),
            ("Drive torque", "Nm"),
            ("Motor current", "A"),
            ("Bearing temperature", "°C"),
            ("Vibration", "mm/s"),
            ("Batch time", "min"),
        ],
    },
    "Industrial conveyor": {
        "description": "Material-handling system that transports products or bulk materials.",
        "sensors": [
            ("Belt speed", "m/s"),
            ("Motor current", "A"),
            ("Drive temperature", "°C"),
            ("Bearing vibration", "mm/s"),
            ("Belt load", "kg"),
            ("Gearbox temperature", "°C"),
        ],
    },
    "Industrial pumps & heat exchangers": {
        "description": "Fluid-handling and thermal equipment. Select the relevant measurements for the installed asset.",
        "sensors": [
            ("Inlet pressure", "bar"),
            ("Outlet pressure", "bar"),
            ("Flow rate", "m³/h"),
            ("Vibration", "mm/s"),
            ("Bearing temperature", "°C"),
            ("Differential temperature", "°C"),
        ],
    },
}

# Models are deliberately marked unavailable until they have been trained and
# validated on suitable machine-specific data. The existing AI4I model remains
# available in the original AI4I analysis modes; it is not silently reused here.
MACHINE_MODEL_STATUS = {
    "CNC machining center": "In development — first machine-specific model",
    "Injection molding machine": "Planned",
    "Industrial robot": "Planned",
    "Lathe machine": "Planned",
    "Milling machine": "Planned",
    "Laser cutting machine": "Planned",
    "Automatic packaging machine": "Planned",
    "Industrial mixer": "Planned",
    "Industrial conveyor": "Planned",
    "Industrial pumps & heat exchangers": "Planned",
}

# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def analyse_machine(values):

    input_data = pd.DataFrame([values], columns=FEATURES)

    probability = model.predict_proba(input_data)[0][1]
    risk = probability * 100

    if probability < THRESHOLD:
        status = "NORMAL"
        color = "green"
    elif risk < 70:
        status = "WARNING"
        color = "orange"
    else:
        status = "CRITICAL"
        color = "red"

    failure_type = None
    recommendation = "Continue routine preventive maintenance."

    if probability >= THRESHOLD:
        prediction = type_model.predict(input_data)[0]
        failure_type = str(prediction)

        if failure_type in FAILURE_INFO:
            recommendation = FAILURE_INFO[failure_type]["recommendation"]
        else:
            failure_type = "Uncertain"
            recommendation = (
                "The failure type is uncertain. Arrange a detailed "
                "machine inspection."
            )

    return probability, risk, status, color, failure_type, recommendation


# --------------------------------------------------
# SHAP EXPLANATION
# --------------------------------------------------

@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(model)


def show_explanation(values):

    st.subheader("Explainable AI — SHAP")
    st.caption(
        "Shows which machine parameters influenced this model prediction. "
        "These are model explanations, not proof of physical causation."
    )

    try:
        explainer = load_explainer()
        input_data = pd.DataFrame([values], columns=FEATURES)

        shap_values = explainer.shap_values(input_data)

        if isinstance(shap_values, list):
            contributions = np.asarray(shap_values[-1]).reshape(-1)
        else:
            contributions = np.asarray(shap_values)

            if contributions.ndim == 3:
                contributions = contributions[0, :, -1]
            else:
                contributions = contributions.reshape(-1)

        if len(contributions) != len(FEATURES):
            raise ValueError("Unexpected SHAP output dimensions.")

        explanation = pd.DataFrame({
            "Machine parameter": FEATURES,
            "SHAP impact": contributions
        })

        explanation["Absolute impact"] = explanation["SHAP impact"].abs()
        explanation = explanation.sort_values(
            "Absolute impact", ascending=True
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        ax.barh(
            explanation["Machine parameter"],
            explanation["SHAP impact"]
        )
        ax.axvline(0, linewidth=1)
        ax.set_xlabel("SHAP value (model output impact)")
        ax.set_title("Feature contribution to this prediction")
        ax.grid(axis="x", alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            explanation[["Machine parameter", "SHAP impact"]],
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:
        st.warning(f"SHAP explanation unavailable for this prediction: {e}")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Predictive Maintenance")
st.sidebar.caption("AI-powered industrial machine monitoring")

mode = st.sidebar.radio(
    "Select monitoring mode",
    [
        "Search Machine",
        "Manual Analysis",
        "Simulated Live Monitoring",
        "Multi-Machine Dashboard",
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### System information")
st.sidebar.write("Main model: Gradient Boosting")
st.sidebar.write("Failure diagnosis: Random Forest")
st.sidebar.write("Explainability: SHAP")
st.sidebar.write(f"Decision threshold: {THRESHOLD:.0%}")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("⚙️ AI Predictive Maintenance System")
st.markdown(
    "### Intelligent Machine Failure Prediction & Monitoring"
)

st.caption(
    "Industrial machine platform prototype | AI4I 2020 model retained for its original supported use case"
)

# --------------------------------------------------
# SESSION HISTORY
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "stream_index" not in st.session_state:
    st.session_state.stream_index = 0

# --------------------------------------------------
# DATASET AND MODEL METRICS
# --------------------------------------------------

with st.expander("📊 Dataset and model information"):

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset records", f"{len(df):,}")
    c2.metric("Dataset features", len(df.columns))
    c3.metric(
        "Failure records",
        int(df["Machine failure"].sum())
    )
    c4.metric(
        "Failure rate",
        f"{df['Machine failure'].mean() * 100:.2f}%"
    )

    st.markdown("#### Main model performance")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Accuracy", "98.25%")
    c2.metric("Precision", "72.60%")
    c3.metric("Recall", "77.94%")
    c4.metric("F1 score", "75.18%")
    c5.metric("ROC-AUC", "96.56%")

    st.markdown("#### Failure type model")

    st.metric("Accuracy", "93.55%")

    st.caption(
        "Reported test-set results from the trained models. "
        "Performance values are not live measurements."
    )

    st.markdown("#### Dataset source")
    st.write(
        "AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository."
    )
    st.write(
        "https://archive.ics.uci.edu/dataset/601/ai4i"
    )
    st.caption("Dataset license: CC BY 4.0. Please attribute UCI.")

# --------------------------------------------------
# INDUSTRIAL MACHINE SELECTION
# --------------------------------------------------

if mode == "Search Machine":

    st.header("🔎 Search Machine")
    st.write(
        "Search for or select any of the 10 industrial machine categories, "
        "and prepare a machine-specific record for predictive-maintenance model development."
    )

    st.info(
        "The ten machine categories are available in the interface now. "
        "Machine-specific AI models are being developed progressively. "
        "This page currently collects operating data; it does not generate an "
        "AI failure prediction for categories whose model is not yet trained and validated."
    )

    selected_machine_type = st.selectbox(
        "Search Machine — type a machine name or select from all 10 categories",
        options=list(MACHINE_PROFILES.keys()),
        index=0,
        help="Start typing a machine name to find it quickly."
    )

    profile = MACHINE_PROFILES[selected_machine_type]
    st.subheader(selected_machine_type)
    st.caption(profile["description"])

    model_status = MACHINE_MODEL_STATUS[selected_machine_type]
    if selected_machine_type == "CNC machining center":
        st.warning(f"Model status: {model_status}. Sensor-input interface is ready; model training and validation are still required.")
    else:
        st.caption(f"Model status: {model_status}")

    st.markdown("#### Machine operating parameters")
    st.caption(
        "Enter actual readings from the machine's sensors. Leave a field at 0 only "
        "if zero is a genuine measured value; do not use zero to represent a missing sensor."
    )

    with st.form("industrial_machine_input_form"):
        machine_label = st.text_input(
            "Machine name / asset ID (optional)",
            placeholder="Example: CNC-01"
        )

        input_values = {}
        input_columns = st.columns(2)

        for index, (sensor_name, unit) in enumerate(profile["sensors"]):
            with input_columns[index % 2]:
                input_values[sensor_name] = st.number_input(
                    f"{sensor_name} ({unit})",
                    min_value=0.0,
                    value=0.0,
                    step=0.1,
                    format="%.2f",
                    key=f"industrial_{selected_machine_type}_{sensor_name}"
                )

        submitted_machine_data = st.form_submit_button(
            "Save machine readings",
            use_container_width=True
        )

    if submitted_machine_data:
        record = {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Machine category": selected_machine_type,
            "Machine name / asset ID": machine_label.strip() or "Not specified",
            **input_values,
        }

        if "industrial_machine_records" not in st.session_state:
            st.session_state.industrial_machine_records = []

        st.session_state.industrial_machine_records.append(record)
        st.session_state.latest_industrial_record = record

    if "latest_industrial_record" in st.session_state:
        latest_record = st.session_state.latest_industrial_record
        if latest_record["Machine category"] == selected_machine_type:
            st.divider()
            st.subheader("Saved machine readings")
            st.dataframe(
                pd.DataFrame([latest_record]),
                use_container_width=True,
                hide_index=True
            )
            st.warning(
                "AI prediction is not enabled for this machine category yet. "
                "We must first train and validate a model using representative, "
                "labelled failure and normal-operation data for this machine type."
            )

    if "industrial_machine_records" in st.session_state and st.session_state.industrial_machine_records:
        st.divider()
        st.subheader("Saved machine input records")
        records_df = pd.DataFrame(st.session_state.industrial_machine_records)
        st.dataframe(records_df.tail(20), use_container_width=True, hide_index=True)
        records_csv = records_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download machine input records (CSV)",
            data=records_csv,
            file_name="industrial_machine_input_records.csv",
            mime="text/csv"
        )

# --------------------------------------------------
# MANUAL ANALYSIS
# --------------------------------------------------

elif mode == "Manual Analysis":

    st.header("🔧 Manual Machine Analysis")
    st.write("Enter machine operating parameters below.")

    defaults = {
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500.0,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100.0
    }

    with st.form("manual_analysis"):

        col1, col2 = st.columns(2)

        values = {}

        for i, feature in enumerate(FEATURES):

            source = df[feature]

            low = float(source.min())
            high = float(source.max())
            default = defaults.get(feature, float(source.median()))
            default = min(max(default, low), high)

            with (col1 if i % 2 == 0 else col2):
                values[feature] = st.number_input(
                    feature,
                    min_value=low,
                    max_value=high,
                    value=default,
                    step=0.1,
                    format="%.2f"
                )

        submitted = st.form_submit_button(
            "🔍 Analyse Machine",
            use_container_width=True
        )

    if submitted:

        probability, risk, status, color, failure_type, recommendation = (
            analyse_machine(values)
        )

        st.session_state.current_values = values
        st.session_state.current_result = (
            probability, risk, status, color,
            failure_type, recommendation
        )

        st.session_state.history.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Failure probability (%)": round(risk, 2),
            "Status": status,
            "Failure type": failure_type or "None"
        })

    if "current_result" in st.session_state:

        probability, risk, status, color, failure_type, recommendation = (
            st.session_state.current_result
        )

        st.divider()
        st.subheader("Prediction Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Failure probability", f"{risk:.2f}%")
        c2.metric("Machine status", status)
        c3.metric(
            "Decision threshold",
            f"{THRESHOLD * 100:.0f}%"
        )

        if status == "NORMAL":
            st.success("Machine condition is within the model's normal-risk band.")
        elif status == "WARNING":
            st.warning("Elevated failure risk. Schedule an inspection.")
        else:
            st.error("Critical predicted risk. Immediate inspection is recommended.")

        st.progress(min(max(probability, 0.0), 1.0))

        st.markdown("#### Failure diagnosis")

        if failure_type:
            if failure_type in FAILURE_INFO:
                st.write(
                    f"**Predicted failure:** "
                    f"{FAILURE_INFO[failure_type]['name']} ({failure_type})"
                )
            else:
                st.write("**Predicted failure:** Uncertain")
        else:
            st.write("No failure type diagnosis triggered.")

        st.info(f"**Maintenance recommendation:** {recommendation}")

        st.divider()
        show_explanation(st.session_state.current_values)

# --------------------------------------------------
# MULTI-MACHINE DASHBOARD
# --------------------------------------------------

elif mode == "Multi-Machine Dashboard":

    st.header("🏭 Multi-Machine Monitoring Dashboard")

    st.warning(
        "Simulation mode: Five virtual machines are represented "
        "using sample records from the AI4I dataset. "
        "These are not connected to physical machines."
    )

    # Create five virtual machines
    if "fleet_data" not in st.session_state:

        sample_rows = df.sample(n=5, random_state=42)

        fleet = {}

        for i, (_, row) in enumerate(sample_rows.iterrows()):

            machine_name = f"Machine {i + 1:02d}"

            values = {
                feature: float(row[feature])
                for feature in FEATURES
            }

            fleet[machine_name] = values

        st.session_state.fleet_data = fleet

    # Store historical readings separately for each virtual machine.
    if "fleet_history" not in st.session_state:
        st.session_state.fleet_history = {
            machine_name: []
            for machine_name in st.session_state.fleet_data
        }

    if "maintenance_alerts" not in st.session_state:
        st.session_state.maintenance_alerts = []

    if "fleet_last_status" not in st.session_state:
        st.session_state.fleet_last_status = {}

    # Live simulation controls
    st.subheader("⚙️ Live Simulation Controls")

    if "simulation_running" not in st.session_state:
        st.session_state.simulation_running = False

    col1, col2 = st.columns(2)

    with col1:
        if st.button("▶ Start Simulation", use_container_width=True):
            st.session_state.simulation_running = True

    with col2:
        if st.button("⏸ Pause Simulation", use_container_width=True):
            st.session_state.simulation_running = False

    if st.session_state.simulation_running:
        st_autorefresh(
            interval=2000,
            key="machine_refresh"
        )
        st.success("Simulation running — virtual readings update every 2 seconds.")
    else:
        st.info("Simulation paused. Press Start Simulation to collect historical readings.")

    # Update readings for all five virtual machines while simulation is running.
    if st.session_state.simulation_running:

        for machine_name, values in st.session_state.fleet_data.items():

            values["Air temperature [K]"] += np.random.uniform(-1.0, 1.5)
            values["Process temperature [K]"] += np.random.uniform(-1.0, 1.5)
            values["Rotational speed [rpm]"] += np.random.uniform(-50, 50)
            values["Torque [Nm]"] += np.random.uniform(-2.0, 2.0)
            values["Tool wear [min]"] += np.random.uniform(0.5, 1.5)

            # Keep readings within the dataset's observed limits.
            for feature in FEATURES:
                values[feature] = float(np.clip(
                    values[feature],
                    df[feature].min(),
                    df[feature].max()
                ))

    # Analyse all machines.
    fleet_results = {}

    for machine_name, values in st.session_state.fleet_data.items():
        fleet_results[machine_name] = analyse_machine(values)

    # Save one historical snapshot per machine on each simulation refresh.
    if st.session_state.simulation_running:

        timestamp = datetime.now()

        for machine_name, result in fleet_results.items():

            probability, risk, status, color, failure_type, recommendation = result
            values = st.session_state.fleet_data[machine_name]

            snapshot = {
                "Time": timestamp,
                "Failure Risk (%)": round(risk, 2),
                "Status": status,
                "Predicted Failure Type": failure_type or "None",
                "Air Temperature (K)": round(values["Air temperature [K]"], 2),
                "Process Temperature (K)": round(values["Process temperature [K]"], 2),
                "RPM": round(values["Rotational speed [rpm]"], 2),
                "Torque (Nm)": round(values["Torque [Nm]"], 2),
                "Tool Wear (min)": round(values["Tool wear [min]"], 2)
            }

            machine_history = st.session_state.fleet_history[machine_name]
            machine_history.append(snapshot)

            # Keep the most recent 300 readings per machine.
            if len(machine_history) > 300:
                del machine_history[:-300]

            previous_status = st.session_state.fleet_last_status.get(machine_name)

            # Log a maintenance alert only when a machine enters CRITICAL status.
            if status == "CRITICAL" and previous_status != "CRITICAL":
                st.session_state.maintenance_alerts.append({
                    "Time": timestamp,
                    "Machine": machine_name,
                    "Failure Risk (%)": round(risk, 2),
                    "Predicted Failure Type": failure_type or "Uncertain",
                    "Recommendation": recommendation
                })

            st.session_state.fleet_last_status[machine_name] = status

    # Fleet summary.
    normal_count = sum(
        1 for result in fleet_results.values()
        if result[2] == "NORMAL"
    )

    warning_count = sum(
        1 for result in fleet_results.values()
        if result[2] == "WARNING"
    )

    critical_count = sum(
        1 for result in fleet_results.values()
        if result[2] == "CRITICAL"
    )

    st.subheader("Fleet Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Machines", len(fleet_results))
    c2.metric("Normal", normal_count)
    c3.metric("Warning", warning_count)
    c4.metric("Critical", critical_count)

    st.divider()

    # Maintenance alerts.
    st.subheader("🚨 Maintenance Alerts")

    active_critical = [
        (machine_name, result)
        for machine_name, result in fleet_results.items()
        if result[2] == "CRITICAL"
    ]

    if active_critical:
        for machine_name, result in active_critical:
            _, risk, _, _, failure_type, recommendation = result
            st.error(
                f"{machine_name} is CRITICAL — predicted failure risk: "
                f"{risk:.2f}%. Diagnosis: {failure_type or 'Uncertain'}. "
                f"Action: {recommendation}"
            )
    else:
        st.success("No machines are currently in the CRITICAL risk category.")

    if st.session_state.maintenance_alerts:
        with st.expander("Maintenance alert event history"):
            alerts_df = pd.DataFrame(st.session_state.maintenance_alerts)
            st.dataframe(
                alerts_df.sort_values("Time", ascending=False),
                use_container_width=True,
                hide_index=True
            )
    else:
        st.caption("No critical-status transitions have been recorded yet. Start the simulation to monitor alerts.")

    st.divider()

    # Individual machine monitoring.
    st.subheader("Individual Machine Status")

    for machine_name, result in fleet_results.items():

        probability, risk, status, color, failure_type, recommendation = result
        values = st.session_state.fleet_data[machine_name]

        with st.container(border=True):

            col1, col2, col3 = st.columns(3)
            col1.write(f"**{machine_name}**")
            col2.metric("Failure Risk", f"{risk:.2f}%")
            col3.metric("Status", status)

            st.caption(
                f"RPM: {values['Rotational speed [rpm]']:.2f} | "
                f"Torque: {values['Torque [Nm]']:.2f} | "
                f"Tool Wear: {values['Tool wear [min]']:.2f} min"
            )

            st.progress(min(max(probability, 0.0), 1.0))

    st.divider()

    # Machine-wise historical trends and downloadable reports.
    st.subheader("📈 Machine History & Trends")
    st.caption(
        "Each chart uses readings collected during this session's virtual simulation. "
        "Up to the latest 300 readings are retained per machine."
    )

    for machine_name in st.session_state.fleet_data:

        machine_history = st.session_state.fleet_history[machine_name]

        with st.expander(f"📊 {machine_name} — Trends & Report"):

            if machine_history:

                history_df = pd.DataFrame(machine_history)
                chart_df = history_df.set_index("Time")

                st.markdown("**1. Failure-risk trend**")
                st.line_chart(
                    chart_df[["Failure Risk (%)"]],
                    y_label="Failure risk (%)"
                )

                st.markdown("**2. Temperature history**")
                st.line_chart(
                    chart_df[[
                        "Air Temperature (K)",
                        "Process Temperature (K)"
                    ]],
                    y_label="Temperature (K)"
                )

                st.markdown("**3. Rotational-speed history**")
                st.line_chart(
                    chart_df[["RPM"]],
                    y_label="Rotational speed (rpm)"
                )

                st.markdown("**4. Tool-wear progression**")
                st.line_chart(
                    chart_df[["Tool Wear (min)"]],
                    y_label="Tool wear (min)"
                )

                st.markdown("**Recent readings**")
                st.dataframe(
                    history_df.tail(10),
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = history_df.to_csv(index=False).encode("utf-8")
                safe_machine_name = machine_name.lower().replace(" ", "_")

                st.download_button(
                    label=f"⬇ Download {machine_name} report (CSV)",
                    data=csv_data,
                    file_name=f"{safe_machine_name}_report.csv",
                    mime="text/csv",
                    key=f"download_report_{safe_machine_name}"
                )

            else:
                st.info(
                    "No historical readings yet. Start the simulation and "
                    "wait for a few refresh cycles to generate this machine's report."
                )

    st.divider()

    # Detailed machine selection.
    st.subheader("Machine Details")

    selected_machine = st.selectbox(
        "Select a machine",
        list(st.session_state.fleet_data.keys())
    )

    selected_values = st.session_state.fleet_data[selected_machine]
    result = fleet_results[selected_machine]

    probability, risk, status, color, failure_type, recommendation = result

    st.write(f"### {selected_machine}")

    c1, c2 = st.columns(2)
    c1.metric("Failure Probability", f"{risk:.2f}%")
    c2.metric("Machine Status", status)

    st.write("**Operating Parameters**")
    st.dataframe(
        pd.DataFrame([selected_values]),
        use_container_width=True,
        hide_index=True
    )

    if failure_type:
        st.write(f"**Predicted Failure Type:** {failure_type}")
    else:
        st.write("**Predicted Failure Type:** None")

    st.info(f"**Maintenance Recommendation:** {recommendation}")

    st.subheader("Machine Explainability (SHAP)")
    show_explanation(selected_values)

# --------------------------------------------------
# SIMULATED LIVE MONITORING
# --------------------------------------------------

elif mode == "Simulated Live Monitoring":

    st.header("📡 Simulated Live Machine Monitoring")

    st.warning(
        "Demonstration mode: readings are taken sequentially from the "
        "AI4I dataset. This is simulated streaming, not live hardware telemetry."
    )

    total_rows = len(df)

    st.write(f"Available simulated readings: {total_rows:,}")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("▶ Next simulated reading", use_container_width=True):
            st.session_state.stream_index = (
                st.session_state.stream_index + 1
            ) % total_rows

            row = df.iloc[st.session_state.stream_index]
            values = {feature: float(row[feature]) for feature in FEATURES}

            result = analyse_machine(values)

            probability, risk, status, color, failure_type, recommendation = result

            st.session_state.current_values = values
            st.session_state.current_result = result

            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Failure probability (%)": round(risk, 2),
                "Status": status,
                "Failure type": failure_type or "None"
            })

    with col2:
        if st.button("↺ Reset stream", use_container_width=True):
            st.session_state.stream_index = 0
            st.session_state.history = []
            st.session_state.pop("current_result", None)
            st.session_state.pop("current_values", None)
            st.rerun()

    st.caption(
        f"Current dataset row: {st.session_state.stream_index + 1} / {total_rows}"
    )

    if "current_result" in st.session_state:

        probability, risk, status, color, failure_type, recommendation = (
            st.session_state.current_result
        )

        st.divider()
        st.subheader("Latest machine prediction")

        c1, c2, c3 = st.columns(3)

        c1.metric("Failure probability", f"{risk:.2f}%")
        c2.metric("Machine status", status)
        c3.metric("Failure diagnosis", failure_type or "None")

        if status == "NORMAL":
            st.success("Machine condition is within the normal-risk band.")
        elif status == "WARNING":
            st.warning("Elevated failure risk detected.")
        else:
            st.error("Critical predicted risk detected.")

        st.progress(min(max(probability, 0.0), 1.0))

        st.info(f"**Maintenance recommendation:** {recommendation}")

        st.markdown("#### Current operating parameters")

        st.dataframe(
            pd.DataFrame(
                [st.session_state.current_values]
            ),
            use_container_width=True,
            hide_index=True
        )

        show_explanation(st.session_state.current_values)

# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.divider()
st.header("📈 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.line_chart(
        history_df["Failure probability (%)"],
        y_label="Failure probability (%)"
    )

    st.dataframe(
        history_df.tail(20),
        use_container_width=True,
        hide_index=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download prediction history",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv"
    )

else:
    st.info("No predictions yet. Run an analysis to create history.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI Predictive Maintenance | Multi-machine interface with progressively developed AI models"
)

st.caption(
    "Academic prototype. Predictions support maintenance decisions "
    "but do not replace professional machine inspection."
)
