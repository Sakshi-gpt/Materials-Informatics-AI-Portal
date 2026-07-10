"""
app.py – Hot Strip Rolling Process Parameter Optimization
         Roll-Bending Force Prediction via IBM Watson Machine Learning

IBM SkillsBuild AICTE Internship Capstone Project
Authentication: IAM API Key + Watson Studio Project ID (no CRN dependency)
"""

import os
import logging
from flask import Flask, render_template, request, redirect, url_for, session
from dotenv import load_dotenv

# ── Load environment variables from .env ────────────────────────────────────
load_dotenv()

# ── Logging Configuration ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ── Flask App Initialisation ─────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-in-production")

# ── WML Credential Block ─────────────────────────────────────────────────────
WML_CREDENTIALS = {
    "apikey": os.getenv("IBM_API_KEY", ""),
    "url":    os.getenv("WML_URL",     "https://us-south.ml.cloud.ibm.com"),
}
PROJECT_ID    = os.getenv("PROJECT_ID",    "")
DEPLOYMENT_ID = os.getenv("DEPLOYMENT_ID", "")

# ── Feature Schema ───────────────────────────────────────────────────────────
# Order must match the exact column order expected by the deployed pipeline.
FEATURE_SCHEMA = [
    {
        "key":     "deformation_resistance",
        "label":   "Deformation Resistance",
        "unit":    "MPa",
        "min":     50.0,
        "max":     250.0,
        "default": 120.0,
        "step":    "0.1",
        "tip":     "Flow stress of the strip material at rolling temperature.",
    },
    {
        "key":     "entry_temperature",
        "label":   "Entry Temperature",
        "unit":    "°C",
        "min":     850.0,
        "max":     1200.0,
        "default": 1050.0,
        "step":    "1",
        "tip":     "Strip temperature at the roll-bite entrance.",
    },
    {
        "key":     "exit_temperature",
        "label":   "Exit Temperature",
        "unit":    "°C",
        "min":     800.0,
        "max":     1050.0,
        "default": 920.0,
        "step":    "1",
        "tip":     "Strip temperature immediately after the roll gap.",
    },
    {
        "key":     "friction_coefficient",
        "label":   "Friction Coefficient",
        "unit":    "μ",
        "min":     0.1,
        "max":     0.5,
        "default": 0.3,
        "step":    "0.01",
        "tip":     "Coulomb friction at the roll–strip interface.",
    },
    {
        "key":     "reduction_ratio",
        "label":   "Reduction Ratio",
        "unit":    "%",
        "min":     10.0,
        "max":     50.0,
        "default": 30.0,
        "step":    "0.1",
        "tip":     "Percentage thickness reduction per pass.",
    },
    {
        "key":     "roll_diameter",
        "label":   "Roll Diameter",
        "unit":    "mm",
        "min":     400.0,
        "max":     800.0,
        "default": 600.0,
        "step":    "1",
        "tip":     "Nominal diameter of the work roll.",
    },
    {
        "key":     "rolling_speed",
        "label":   "Rolling Speed",
        "unit":    "m/s",
        "min":     1.0,
        "max":     10.0,
        "default": 4.5,
        "step":    "0.1",
        "tip":     "Exit strip velocity at the roll gap.",
    },
    {
        "key":     "strain_rate",
        "label":   "Strain Rate",
        "unit":    "s⁻¹",
        "min":     1.0,
        "max":     100.0,
        "default": 15.0,
        "step":    "0.1",
        "tip":     "Effective strain rate in the deformation zone.",
    },
    {
        "key":     "strip_thickness",
        "label":   "Strip Thickness",
        "unit":    "mm",
        "min":     5.0,
        "max":     100.0,
        "default": 25.0,
        "step":    "0.1",
        "tip":     "Incoming strip gauge before the pass.",
    },
]

# ── Input Parsing & Validation ───────────────────────────────────────────────

def parse_and_validate_inputs(form_data: dict) -> tuple[dict, list[str]]:
    """
    Parse HTML form data into validated floats.

    Rules
    -----
    - Empty string  → replaced by feature default.
    - Non-numeric   → replaced by feature default (warning logged).
    - Out-of-range  → clamped to [min, max] with a warning returned to UI.

    Returns
    -------
    values   : dict  {feature_key: float}
    warnings : list  human-readable warning strings shown in the UI
    """
    values   = {}
    warnings = []

    for feat in FEATURE_SCHEMA:
        key     = feat["key"]
        raw     = form_data.get(key, "").strip()
        default = feat["default"]

        # ── Empty or missing ─────────────────────────────────────────────
        if raw == "":
            values[key] = default
            warnings.append(
                f"'{feat['label']}' was blank – using metallurgical default "
                f"({default} {feat['unit']})."
            )
            continue

        # ── Non-numeric ──────────────────────────────────────────────────
        try:
            value = float(raw)
        except ValueError:
            values[key] = default
            warnings.append(
                f"'{feat['label']}' received non-numeric input '{raw}' – "
                f"using default ({default} {feat['unit']})."
            )
            continue

        # ── Range clamping ───────────────────────────────────────────────
        lo, hi = feat["min"], feat["max"]
        if value < lo:
            warnings.append(
                f"'{feat['label']}' value {value} is below minimum {lo} "
                f"{feat['unit']} – clamped to {lo}."
            )
            value = lo
        elif value > hi:
            warnings.append(
                f"'{feat['label']}' value {value} exceeds maximum {hi} "
                f"{feat['unit']} – clamped to {hi}."
            )
            value = hi

        values[key] = value

    return values, warnings


# ── WML Scoring ──────────────────────────────────────────────────────────────

def score_with_wml(feature_values: dict) -> float:
    """
    Build the WML scoring payload and call the deployed model endpoint.

    The payload follows Watson ML's standard tabular scoring format:
        { "input_data": [{ "fields": [...], "values": [[...]] }] }

    Returns the predicted bending_force (float).
    Raises RuntimeError on any WML / network failure.
    """
    try:
        from ibm_watsonx_ai import APIClient           # local import keeps
        from ibm_watsonx_ai.deployments import Deployments  # startup fast
    except ImportError as exc:
        raise RuntimeError(
            "ibm-watsonx-ai is not installed. "
            "Run: pip install ibm-watsonx-ai"
        ) from exc

    if not WML_CREDENTIALS["apikey"]:
        raise RuntimeError(
            "IBM_API_KEY is not set. Please configure your .env file."
        )
    if not PROJECT_ID:
        raise RuntimeError(
            "PROJECT_ID is not set. Please configure your .env file."
        )
    if not DEPLOYMENT_ID:
        raise RuntimeError(
            "DEPLOYMENT_ID is not set. Please configure your .env file."
        )

    logger.info("Initialising WML APIClient …")
    client = APIClient(WML_CREDENTIALS, project_id=PROJECT_ID)

    # Build ordered feature list matching the training column order.
    # The AutoAI pipeline was trained on a dataset where bending_force was
    # the first column; the deployed model schema therefore expects all 10
    # columns (including the target) in the input_data payload.  We send
    # bending_force as 0.0 — the value is ignored for prediction but its
    # presence satisfies the column-count check.
    fields = ["bending_force"] + [f["key"] for f in FEATURE_SCHEMA]
    values = [[0.0] + [feature_values[k] for k in fields[1:]]]

    payload = {
        "input_data": [
            {
                "fields": fields,
                "values": values,
            }
        ]
    }

    logger.info("Sending scoring request to deployment %s …", DEPLOYMENT_ID)
    # Work around two ibm-watsonx-ai bugs:
    #  1. _validate_and_prepare_score() does `del params["space_id"]`
    #     unconditionally; with project_id auth there is no space_id key
    #     → KeyError.
    #  2. The predictions endpoint rejects project_id/space_id as query
    #     params ("invalid_string_parameter") — only "version" is valid.
    # We replicate what score() does after that broken helper, passing
    # only the version param.
    scoring_url = client._href_definitions.get_deployment_predictions_href(
        DEPLOYMENT_ID
    )
    # The predictions endpoint only accepts "version"; project_id/space_id
    # are context for the client but must NOT be sent as query params here.
    params = {"version": client._params()["version"]}
    raw = client.httpx_client.post(
        scoring_url,
        json=payload,
        params=params,
        headers=client._get_headers(),
    )
    response = Deployments._handle_response(200, "scoring", raw)
    logger.info("Raw WML response: %s", response)

    # ── Extract prediction ───────────────────────────────────────────────
    # AutoAI pipelines return values as a list-of-rows where each cell may
    # itself be a list (e.g. [[predicted_value]]).  We unwrap one extra
    # level with a helper so float() always receives a scalar.
    def _scalar(v):
        while isinstance(v, (list, tuple)):
            v = v[0]
        return v

    try:
        predictions = response["predictions"][0]
        target_idx  = predictions["fields"].index("prediction")
        # Model was trained on raw force in Newtons; convert to kN for the
        # insights engine and UI which operate in kN.
        bending_force = float(_scalar(predictions["values"][0][target_idx])) / 1000.0
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise RuntimeError(
            f"Unexpected WML response structure: {response}"
        ) from exc

    return bending_force


# ── Metallurgical Insights Engine ────────────────────────────────────────────

def generate_metallurgical_insights(
    bending_force: float,
    inputs: dict,
) -> dict:
    """
    Analyse the predicted bending force against processing conditions and
    produce domain-specific insights for the operator.

    Returns a dictionary with three insight categories:
        - shape_defect      : strip crown / flatness assessment
        - drx_analysis      : dynamic recrystallisation status
        - recommendation    : actionable process update
    and a severity level: 'good' | 'warning' | 'critical'
    """
    insights = {}

    entry_temp   = inputs["entry_temperature"]
    strain_rate  = inputs["strain_rate"]
    reduction    = inputs["reduction_ratio"]
    roll_speed   = inputs["rolling_speed"]
    friction     = inputs["friction_coefficient"]

    # ── 1. Shape Defect / Strip Crown Assessment ─────────────────────────
    if bending_force < 500:
        insights["shape_defect"] = {
            "status":  "Optimal",
            "level":   "good",
            "message": (
                f"Predicted bending force of {bending_force:.1f} kN is within "
                "the safe operating window. Roll deflection is adequately "
                "compensated; strip crown and edge-wave defects are unlikely."
            ),
        }
    elif bending_force < 1500:
        insights["shape_defect"] = {
            "status":  "Elevated – Monitor",
            "level":   "warning",
            "message": (
                f"Bending force of {bending_force:.1f} kN indicates moderate "
                "roll deflection. Periodic flatness measurement is advised. "
                "Consider mild positive bending (+5–10%) to counteract crown."
            ),
        }
    else:
        insights["shape_defect"] = {
            "status":  "Critical – Action Required",
            "level":   "critical",
            "message": (
                f"Bending force of {bending_force:.1f} kN is severely elevated. "
                "Significant roll deflection expected; risk of strip crown, "
                "edge buckle, or centre-wave defects is HIGH. Immediate "
                "schedule review or pass-reduction adjustment is required."
            ),
        }

    # ── 2. Dynamic Recrystallisation (DRX) Analysis ──────────────────────
    drx_suppressed = entry_temp < 950 or strain_rate > 60
    if drx_suppressed:
        reasons = []
        if entry_temp < 950:
            reasons.append(
                f"entry temperature ({entry_temp}°C) is below the optimal "
                "DRX onset threshold (~950°C)"
            )
        if strain_rate > 60:
            reasons.append(
                f"strain rate ({strain_rate} s⁻¹) exceeds 60 s⁻¹, "
                "inhibiting complete recrystallisation"
            )
        insights["drx_analysis"] = {
            "status":  "DRX Suppressed",
            "level":   "warning",
            "message": (
                "Dynamic recrystallisation is likely suppressed because "
                + " and ".join(reasons)
                + ". This leads to a deformed, work-hardened microstructure "
                  "with elevated dislocation density, increasing the measured "
                  "rolling force and contributing to the high bending force "
                  "prediction."
            ),
        }
    else:
        insights["drx_analysis"] = {
            "status":  "DRX Active",
            "level":   "good",
            "message": (
                f"Conditions favour dynamic recrystallisation: entry "
                f"temperature ({entry_temp}°C) is adequate and strain rate "
                f"({strain_rate} s⁻¹) is within the DRX-active range. "
                "Expect equiaxed austenite grains at the roll exit, yielding "
                "good toughness and ductility in the final product."
            ),
        }

    # ── 3. Operational Recommendation ────────────────────────────────────
    recs = []

    if bending_force > 1500:
        recs.append(
            "Reduce the pass schedule reduction ratio by 5–8% to lower "
            "rolling force and bending demand on the work rolls."
        )
    if entry_temp < 950:
        recs.append(
            "Increase furnace soaking time or raise re-heating temperature "
            "by 30–50°C to bring entry temperature above 950°C and promote DRX."
        )
    if strain_rate > 60:
        recs.append(
            f"Decrease rolling speed from {roll_speed} m/s to approximately "
            f"{max(1.0, roll_speed - 1.5):.1f} m/s to reduce strain rate "
            "below the DRX-suppression threshold."
        )
    if friction > 0.4:
        recs.append(
            f"Friction coefficient μ = {friction} is high. Apply roll-gap "
            "lubricant or switch to a smoother roll-surface finish to reduce "
            "interface friction and lower the rolling force."
        )
    if reduction > 40:
        recs.append(
            f"Reduction ratio of {reduction}% per pass is aggressive. "
            "Consider distributing the schedule over an additional pass to "
            "prevent surface cracking and excessive force demand."
        )

    if not recs:
        recs.append(
            "All process parameters are within optimal ranges. Maintain "
            "current settings and continue scheduled roll-wear monitoring."
        )

    insights["recommendation"] = {
        "status":  f"{len(recs)} action(s) identified",
        "level":   "warning" if len(recs) > 1 else "good",
        "points":  recs,
    }

    # ── Overall severity ──────────────────────────────────────────────────
    levels = [
        insights["shape_defect"]["level"],
        insights["drx_analysis"]["level"],
    ]
    if "critical" in levels:
        insights["overall_severity"] = "critical"
    elif "warning" in levels:
        insights["overall_severity"] = "warning"
    else:
        insights["overall_severity"] = "good"

    return insights


# ── Flask Routes ─────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Render the input dashboard with feature schema for the form."""
    return render_template("index.html", features=FEATURE_SCHEMA)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle form submission:
      1. Parse & validate inputs (replace blanks/invalids with defaults).
      2. Call WML scoring endpoint.
      3. Generate metallurgical insights.
      4. Render result dashboard.
    """
    # ── Parse inputs ─────────────────────────────────────────────────────
    feature_values, input_warnings = parse_and_validate_inputs(request.form)

    # ── WML Scoring ───────────────────────────────────────────────────────
    try:
        bending_force = score_with_wml(feature_values)
    except RuntimeError as exc:
        logger.error("WML scoring failed: %s", exc)
        return render_template(
            "result.html",
            error=str(exc),
            features=FEATURE_SCHEMA,
            inputs=feature_values,
            warnings=input_warnings,
        )

    # ── Insights Engine ───────────────────────────────────────────────────
    insights = generate_metallurgical_insights(bending_force, feature_values)

    logger.info(
        "Prediction complete – bending_force=%.2f kN | severity=%s",
        bending_force,
        insights["overall_severity"],
    )

    return render_template(
        "result.html",
        bending_force=round(bending_force, 4),
        inputs=feature_values,
        features=FEATURE_SCHEMA,
        insights=insights,
        warnings=input_warnings,
        error=None,
    )


@app.route("/reset", methods=["GET"])
def reset():
    """Clear session and redirect to the input form."""
    session.clear()
    return redirect(url_for("index"))


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
