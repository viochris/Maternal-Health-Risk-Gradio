# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# --- Standard Libraries ---
import html
import os

# --- Third-Party Libraries ---
import gradio as gr
import requests
import spaces


# ==============================================================================
# 1. GLOBAL CONFIGURATION
# ==============================================================================
# Endpoint URL pointing to the deployed FastAPI backend handling the ML inference.
MATERNAL_HEALTH_RISK_BASE_URL = "https://silvio0-maternal-health-api.hf.space"


# ==============================================================================
# 2. MAIN PROCESSING FUNCTION (API WRAPPER)
# ==============================================================================
@spaces.GPU
def process_maternal_health_api(
    age: int,
    systolic_bp: int,
    diastolic_bp: int,
    blood_glucose: float,
    body_temp: float,
    heart_rate: int,
) -> tuple:
    """
    Intermediary client layer mapping UI inputs to the remote FastAPI server.
    Ensures network reliability and parses JSON responses into Gradio-compatible formats.
    """
    try:
        # Standardized dictionary mapping matching the exact Pydantic schema required by the backend.
        payload = {
            "age": age,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "blood_glucose": blood_glucose,
            "body_temp": body_temp,
            "heart_rate": heart_rate,
        }

        # Synchronous HTTP POST requests to fetch both prediction metrics and the XAI explanation.
        response_pred = requests.post(
            f"{MATERNAL_HEALTH_RISK_BASE_URL}/predict",
            data=payload,
            timeout=15,
        )
        response_explain = requests.post(
            f"{MATERNAL_HEALTH_RISK_BASE_URL}/explain",
            data=payload,
            timeout=30,
        )

        # Execution proceeds strictly only if both API endpoints return a successful 200 OK status.
        if (response_pred and response_pred.status_code == 200) and (
            response_explain and response_explain.status_code == 200
        ):
            pred_data = response_pred.json()
            explain_data = response_explain.json()

            if not pred_data:
                raise gr.Error("🚨 [API ERROR] The prediction endpoint returned an empty JSON payload.")

            # .get() provides safe extraction with fallback defaults to prevent unexpected KeyErrors.
            prediction = pred_data.get("prediction", "")
            prediction_conf = pred_data.get("prediction_conf", "")
            low_risk_score = pred_data.get("low_risk_score")
            mid_risk_score = pred_data.get("mid_risk_score")
            high_risk_score = pred_data.get("high_risk_score")

            # Validating against None guarantees that a probability score of precisely 0.0
            # is not falsely flagged as a missing metric by Python's truthiness rules.
            if not all([
                prediction,
                prediction_conf,
                low_risk_score is not None,
                mid_risk_score is not None,
                high_risk_score is not None,
            ]):
                raise gr.Error("🚨 [API ERROR] The API returned an incomplete set of prediction metrics.")

            # Conversion to native Python float ensures Gradio's JSON serialization operates without errors.
            prob_dict = {
                "Low Risk": float(round(low_risk_score, 4)),
                "Mid Risk": float(round(mid_risk_score, 4)),
                "High Risk": float(round(high_risk_score, 4)),
            }

            if not explain_data:
                raise gr.Error("🚨 [API ERROR] The explanation endpoint returned an empty JSON payload.")

            html_data = explain_data.get("explanation_html", "")
            if not html_data:
                raise gr.Error("🚨 [EXPLANATION ERROR] The API failed to provide the LIME HTML structure.")

            # CSS block overriding default LIME styles to enforce dark mode inside the iframe.
            # Ensures text legibility against dark backgrounds and removes the default white background.
            dark_mode_css = """
            <style>
                body { background-color: transparent !important; color: #E0E0E0 !important; }
                svg text { fill: #E0E0E0 !important; }
                .lime-table { color: #E0E0E0 !important; }
                .lime-table th, .lime-table td { border-color: #444444 !important; }
            </style>
            """

            # String concatenation prepending the custom CSS directly into the raw HTML string.
            html_data = dark_mode_css + html_data

            # html.escape ensures raw HTML strings are safely embedded inside an iframe's srcdoc
            # attribute without breaking the document structure or triggering Gradio's security filters.
            escaped_lime = html.escape(html_data)

            # Custom HTML container holding an isolated iframe to render D3.js JavaScript charts.
            # The iframe background-color is transparent to inherit the parent div's color scheme.
            lime_html_with_bg = f"""
            <div style='background-color: #1E1E1E; padding: 25px; border-radius: 12px; 
                        box-shadow: 0 8px 16px rgba(0,0,0,0.5); border-top: 6px solid #00C9FF; 
                        font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif;'>
                <h2 style='color: #FFFFFF; margin-top: 0; margin-bottom: 5px; font-weight: 700;'>
                    🧠 AI Decision Breakdown
                </h2>
                <p style='color: #A0AEC0; font-size: 15px; margin-top: 0; margin-bottom: 25px; font-weight: 500;'>
                    A transparent view of which specific health metrics positively or negatively impacted the risk prediction.
                </p>
                <iframe srcdoc="{escaped_lime}" width="100%" height="400px" style="border: none; background-color: transparent; border-radius: 8px;"></iframe>
            </div>
            """

            return prediction.upper(), prediction_conf, prob_dict, lime_html_with_bg

        # Explicit error routing for non-200 HTTP responses to pinpoint network or server rejections.
        else:
            if not response_pred or response_pred.status_code != 200:
                status = response_pred.status_code if response_pred is not None else "Unknown"
                raise gr.Error(f"🚨 [API ERROR] Prediction server rejected the request. Status Code: {status}")
            elif not response_explain or response_explain.status_code != 200:
                status = response_explain.status_code if response_explain is not None else "Unknown"
                raise gr.Error(f"🚨 [API ERROR] Explanation server rejected the request. Status Code: {status}")

    # ---------------------------------------------------------
    # EXCEPTION HANDLING & ERROR ROUTING (NETWORK/API LEVEL)
    # ---------------------------------------------------------
    # Pass through intentional Gradio UI errors without re-wrapping them as unknown errors.
    except gr.Error:
        raise

    # 1. Handling dead connections (Server offline, DNS failure, etc.)
    except requests.exceptions.ConnectionError:
        raise gr.Error("🚨 [NETWORK ERROR] Failed to connect to the FastAPI server. Please verify the URL or server status.")

    # 2. Handling requests that exceed the specified timeout thresholds
    except requests.exceptions.Timeout:
        raise gr.Error("🚨 [TIMEOUT ERROR] The API request exceeded the maximum allowed time and was aborted.")

    # 3. Handling responses that are not valid JSON (e.g., HTML error pages like 502 Bad Gateway)
    except requests.exceptions.JSONDecodeError:
        raise gr.Error("🚨 [DATA ERROR] Received an invalid JSON response from the server. The API might be returning an HTML error page.")

    # 4. Fallback block parsing specific dictionary/type logic errors during payload extraction
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e).lower()
        error_raw = str(e)

        if error_type == "KeyError" or "key" in error_msg:
            raise gr.Error(f"🚨 [PAYLOAD ERROR] {error_type}: A required data key is missing in the JSON response. Details: {error_raw}")
        elif error_type == "TypeError" or "type" in error_msg:
            raise gr.Error(f"🚨 [DATA ERROR] {error_type}: Incompatible data type encountered during JSON parsing. Details: {error_raw}")
        else:
            raise gr.Error(f"🚨 [UNKNOWN ERROR] {error_type}: An unexpected system error occurred. Details: {error_raw}")


# ==============================================================================
# 3. GRADIO INTERFACE SETUP & LAUNCH
# ==============================================================================
app = gr.Interface(
    fn=process_maternal_health_api,
    # Input component instances mapping individual clinical features to numerical fields.
    inputs=[
        gr.Number(label="Patient Age (Years)", value=25, minimum=10, maximum=70),
        gr.Number(label="Systolic BP (mmHg)", value=120, minimum=70, maximum=160),
        gr.Number(label="Diastolic BP (mmHg)", value=80, minimum=49, maximum=100),
        gr.Number(label="Blood Glucose (mmol/L)", value=7.5, minimum=6.0, maximum=19.0),
        gr.Number(label="Body Temperature (°F)", value=98.6, minimum=98.0, maximum=103.0),
        gr.Number(label="Heart Rate (BPM)", value=75, minimum=60, maximum=90),
    ],
    # Output component instances mapping prediction attributes to visual UI widgets.
    outputs=[
        gr.Textbox(label="🎉 Predicted Risk Level"),
        gr.Textbox(label="🤖 Model Confidence Score"),
        gr.Label(label="📊 Probability Breakdown"),
        gr.HTML(label="🧠 Explainable AI Breakdown"),
    ],
    title="🩺 Maternal Health Dashboard",
    description=(
        "Input the patient's clinical metrics below. Our Machine Learning model will evaluate "
        "the data to predict potential maternal health risks, ensuring timely and accurate medical insights.\n\n"
        "> ⚠️ This is a technical demonstration and not a medical diagnosis. "
        "For any concern during pregnancy, contact a doctor or midwife."
    ),
    flagging_mode="never",
)

# Server execution binding to environmental configuration for deployment compatibility.
if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        root_path="",
        show_error=True,
        theme=gr.themes.Soft(),
    )
