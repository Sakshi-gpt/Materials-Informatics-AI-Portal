"""
test_app.py – Pytest validation suite for the Hot Strip Rolling Flask App

Tests covered
─────────────
1.  GET /       → index route returns 200 and renders parameter names
2.  POST /predict with all valid inputs → calls mock WML, renders result
3.  POST /predict with blank fields     → defaults substituted, warnings present
4.  POST /predict with non-numeric     → defaults substituted, warnings present
5.  POST /predict with out-of-range lo → values clamped, warnings present
6.  POST /predict with out-of-range hi → values clamped, warnings present
7.  POST /predict when WML raises       → error page rendered, no crash
8.  GET  /reset                         → redirects to /
9.  parse_and_validate_inputs unit test → correct float mapping
10. generate_metallurgical_insights – optimal scenario (good)
11. generate_metallurgical_insights – DRX suppressed scenario (warning)
12. generate_metallurgical_insights – critical force + all triggers
13. score_with_wml – happy path (mocked APIClient)
14. score_with_wml – bad response structure raises RuntimeError
15. score_with_wml – missing credentials raises RuntimeError
"""

import importlib
import sys
import types
import pytest

# ── Stub out ibm_watsonx_ai BEFORE importing app ─────────────────────────────
# This ensures the import at the top of app.py never hard-fails in offline CI.
# Individual tests that need WML behaviour will patch 'app.score_with_wml'
# directly or inject a full MockAPIClient via monkeypatch.
_wml_stub = types.ModuleType("ibm_watsonx_ai")
_wml_stub.APIClient = None                      # placeholder; patched per-test
_dep_stub = types.ModuleType("ibm_watsonx_ai.deployments")
_dep_stub.Deployments = None                    # placeholder; patched per-test
sys.modules.setdefault("ibm_watsonx_ai", _wml_stub)
sys.modules.setdefault("ibm_watsonx_ai.deployments", _dep_stub)

import app as flask_app  # noqa: E402  (must come after stub)
from app import (  # noqa: E402
    parse_and_validate_inputs,
    generate_metallurgical_insights,
    score_with_wml,
    FEATURE_SCHEMA,
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

VALID_FORM = {
    "deformation_resistance": "120.0",
    "entry_temperature":      "1050.0",
    "exit_temperature":       "920.0",
    "friction_coefficient":   "0.3",
    "reduction_ratio":        "30.0",
    "roll_diameter":          "600.0",
    "rolling_speed":          "4.5",
    "strain_rate":            "15.0",
    "strip_thickness":        "25.0",
}

DEFAULTS = {f["key"]: f["default"] for f in FEATURE_SCHEMA}


@pytest.fixture()
def client():
    flask_app.app.config["TESTING"] = True
    flask_app.app.config["WTF_CSRF_ENABLED"] = False
    with flask_app.app.test_client() as c:
        yield c


# ─────────────────────────────────────────────────────────────────────────────
# 1. GET / – Index route
# ─────────────────────────────────────────────────────────────────────────────
class TestIndexRoute:
    def test_index_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_index_contains_all_feature_labels(self, client):
        resp = client.get("/")
        html = resp.data.decode()
        for feat in FEATURE_SCHEMA:
            assert feat["label"] in html, (
                f"Feature label '{feat['label']}' not found in index page"
            )

    def test_index_contains_submit_button(self, client):
        resp = client.get("/")
        assert b"Predict Bending Force" in resp.data


# ─────────────────────────────────────────────────────────────────────────────
# 2. POST /predict – happy path (mocked WML)
# ─────────────────────────────────────────────────────────────────────────────
class TestPredictRoute:
    def test_predict_happy_path(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml", lambda _: 875.42)
        resp = client.post("/predict", data=VALID_FORM)
        assert resp.status_code == 200
        html = resp.data.decode()
        assert "875.42" in html
        assert "Bending Force" in html

    def test_predict_renders_insights_sections(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml", lambda _: 350.0)
        resp = client.post("/predict", data=VALID_FORM)
        html = resp.data.decode()
        assert "Shape Defect Assessment" in html
        assert "Dynamic Recrystallisation" in html
        assert "Operational Recommendation" in html


# ─────────────────────────────────────────────────────────────────────────────
# 3. POST /predict – blank fields fall back to defaults
# ─────────────────────────────────────────────────────────────────────────────
class TestBlankInputHandling:
    def test_all_blank_uses_all_defaults(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml", lambda _: 500.0)
        resp = client.post("/predict", data={})
        assert resp.status_code == 200
        # All 9 warning messages about defaults should appear
        html = resp.data.decode()
        assert "metallurgical default" in html

    def test_partial_blank_uses_defaults_for_missing(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml", lambda _: 600.0)
        partial = {k: v for k, v in VALID_FORM.items() if k != "strain_rate"}
        resp = client.post("/predict", data=partial)
        html = resp.data.decode()
        assert "Strain Rate" in html  # warning mentions the field name
        assert "metallurgical default" in html


# ─────────────────────────────────────────────────────────────────────────────
# 4. POST /predict – non-numeric input
# ─────────────────────────────────────────────────────────────────────────────
class TestNonNumericInput:
    def test_non_numeric_replaced_by_default(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml", lambda _: 400.0)
        bad_data = {**VALID_FORM, "friction_coefficient": "abc"}
        resp = client.post("/predict", data=bad_data)
        html = resp.data.decode()
        assert "non-numeric" in html or "abc" in html


# ─────────────────────────────────────────────────────────────────────────────
# 5 & 6. POST /predict – out-of-range values get clamped
# ─────────────────────────────────────────────────────────────────────────────
class TestOutOfRangeClamping:
    def test_below_min_is_clamped(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml", lambda _: 300.0)
        low_data = {**VALID_FORM, "rolling_speed": "0.1"}  # min is 1.0
        resp = client.post("/predict", data=low_data)
        html = resp.data.decode()
        assert "below minimum" in html or "clamped" in html

    def test_above_max_is_clamped(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml", lambda _: 300.0)
        high_data = {**VALID_FORM, "rolling_speed": "999"}  # max is 10.0
        resp = client.post("/predict", data=high_data)
        html = resp.data.decode()
        assert "exceeds maximum" in html or "clamped" in html


# ─────────────────────────────────────────────────────────────────────────────
# 7. POST /predict – WML raises RuntimeError → error page
# ─────────────────────────────────────────────────────────────────────────────
class TestWMLErrorHandling:
    def test_wml_error_renders_error_page(self, client, monkeypatch):
        def _fail(_inputs):
            raise RuntimeError("Test WML connection failure")
        monkeypatch.setattr(flask_app, "score_with_wml", _fail)
        resp = client.post("/predict", data=VALID_FORM)
        assert resp.status_code == 200
        html = resp.data.decode()
        assert "WML Scoring Error" in html
        assert "Test WML connection failure" in html

    def test_wml_error_page_shows_troubleshooting(self, client, monkeypatch):
        monkeypatch.setattr(flask_app, "score_with_wml",
                            lambda _: (_ for _ in ()).throw(RuntimeError("err")))
        resp = client.post("/predict", data=VALID_FORM)
        html = resp.data.decode()
        assert "Troubleshooting" in html


# ─────────────────────────────────────────────────────────────────────────────
# 8. GET /reset
# ─────────────────────────────────────────────────────────────────────────────
class TestResetRoute:
    def test_reset_redirects_to_index(self, client):
        resp = client.get("/reset")
        assert resp.status_code in (301, 302)
        assert resp.headers["Location"].endswith("/")


# ─────────────────────────────────────────────────────────────────────────────
# 9. parse_and_validate_inputs – unit tests
# ─────────────────────────────────────────────────────────────────────────────
class TestParseAndValidateInputs:
    def test_valid_inputs_return_correct_floats(self):
        values, warnings = parse_and_validate_inputs(VALID_FORM)
        assert warnings == []
        assert values["deformation_resistance"] == 120.0
        assert values["entry_temperature"]      == 1050.0
        assert values["friction_coefficient"]   == 0.3

    def test_empty_string_returns_default(self):
        values, warnings = parse_and_validate_inputs({"rolling_speed": ""})
        assert values["rolling_speed"] == 4.5  # default
        assert any("Rolling Speed" in w for w in warnings)

    def test_non_numeric_returns_default(self):
        values, warnings = parse_and_validate_inputs({"reduction_ratio": "bad"})
        assert values["reduction_ratio"] == 30.0
        assert any("non-numeric" in w for w in warnings)

    def test_below_min_clamped_to_min(self):
        values, warnings = parse_and_validate_inputs({"roll_diameter": "10"})
        assert values["roll_diameter"] == 400.0
        assert any("below minimum" in w for w in warnings)

    def test_above_max_clamped_to_max(self):
        values, warnings = parse_and_validate_inputs({"roll_diameter": "9999"})
        assert values["roll_diameter"] == 800.0
        assert any("exceeds maximum" in w for w in warnings)

    def test_missing_key_returns_default_with_warning(self):
        """Key not present in form_data at all behaves like empty string."""
        values, warnings = parse_and_validate_inputs({})
        for feat in FEATURE_SCHEMA:
            assert values[feat["key"]] == feat["default"]
        assert len(warnings) == len(FEATURE_SCHEMA)

    def test_boundary_values_accepted_without_warning(self):
        boundary = {
            "deformation_resistance": "50.0",   # exact min
            "entry_temperature":      "1200.0",  # exact max
            "exit_temperature":       "800.0",
            "friction_coefficient":   "0.5",
            "reduction_ratio":        "10.0",
            "roll_diameter":          "400.0",
            "rolling_speed":          "10.0",
            "strain_rate":            "100.0",
            "strip_thickness":        "100.0",
        }
        values, warnings = parse_and_validate_inputs(boundary)
        assert warnings == []
        assert values["entry_temperature"] == 1200.0


# ─────────────────────────────────────────────────────────────────────────────
# 10-12. generate_metallurgical_insights – logic unit tests
# ─────────────────────────────────────────────────────────────────────────────
class TestMetallurgicalInsightsEngine:

    BASE_INPUTS = {
        "entry_temperature":   1050.0,
        "exit_temperature":    920.0,
        "strain_rate":         15.0,
        "reduction_ratio":     30.0,
        "rolling_speed":       4.5,
        "friction_coefficient": 0.3,
    }

    def test_optimal_scenario_all_good(self):
        """Low force, good temperature, nominal strain rate → everything green."""
        result = generate_metallurgical_insights(300.0, self.BASE_INPUTS)
        assert result["shape_defect"]["level"]   == "good"
        assert result["drx_analysis"]["level"]   == "good"
        assert result["overall_severity"]        == "good"

    def test_moderate_force_is_warning(self):
        result = generate_metallurgical_insights(1000.0, self.BASE_INPUTS)
        assert result["shape_defect"]["level"] == "warning"

    def test_critical_force_over_1500(self):
        result = generate_metallurgical_insights(1800.0, self.BASE_INPUTS)
        assert result["shape_defect"]["level"]  == "critical"
        assert result["overall_severity"]       == "critical"

    def test_low_entry_temperature_triggers_drx_warning(self):
        low_temp_inputs = {**self.BASE_INPUTS, "entry_temperature": 880.0}
        result = generate_metallurgical_insights(400.0, low_temp_inputs)
        assert result["drx_analysis"]["level"] == "warning"
        assert "DRX Suppressed" in result["drx_analysis"]["status"]

    def test_high_strain_rate_triggers_drx_warning(self):
        high_sr_inputs = {**self.BASE_INPUTS, "strain_rate": 75.0}
        result = generate_metallurgical_insights(400.0, high_sr_inputs)
        assert result["drx_analysis"]["level"] == "warning"

    def test_all_triggers_generates_multiple_recommendations(self):
        """All adverse conditions at once should yield ≥4 recommendations."""
        bad_inputs = {
            "entry_temperature":    870.0,
            "exit_temperature":     810.0,
            "strain_rate":          80.0,
            "reduction_ratio":      45.0,
            "rolling_speed":        9.0,
            "friction_coefficient": 0.45,
        }
        result = generate_metallurgical_insights(1900.0, bad_inputs)
        assert len(result["recommendation"]["points"]) >= 4
        assert result["overall_severity"] == "critical"

    def test_optimal_recommendation_is_maintain_settings(self):
        result = generate_metallurgical_insights(200.0, self.BASE_INPUTS)
        recs = result["recommendation"]["points"]
        assert len(recs) == 1
        assert "Maintain" in recs[0] or "optimal" in recs[0].lower()

    def test_result_contains_all_required_keys(self):
        result = generate_metallurgical_insights(500.0, self.BASE_INPUTS)
        assert "shape_defect"      in result
        assert "drx_analysis"      in result
        assert "recommendation"    in result
        assert "overall_severity"  in result
        for section in ("shape_defect", "drx_analysis"):
            assert "status"  in result[section]
            assert "level"   in result[section]
            assert "message" in result[section]
        assert "points" in result["recommendation"]


# ─────────────────────────────────────────────────────────────────────────────
# 13. score_with_wml – happy path (mock APIClient injected via monkeypatch)
# ─────────────────────────────────────────────────────────────────────────────
class TestScoreWithWML:

    def _make_mock_client(self, prediction_value: float):
        """Return a (MockAPIClient, MockDeployments) pair for the new call path.

        app.score_with_wml now bypasses client.deployments.score() and instead
        calls:
            client._href_definitions.get_deployment_predictions_href(dep_id)
            client._params()["version"]
            client.httpx_client.post(url, json=payload, params=params, headers=…)
            client._get_headers()
            Deployments._handle_response(200, "scoring", raw_response)
        """
        # The 10-column fields list (bending_force placeholder + 9 features)
        all_fields = ["bending_force"] + [f["key"] for f in FEATURE_SCHEMA]
        wml_response = {
            "predictions": [
                {
                    "fields": all_fields + ["prediction"],
                    "values": [[None] * len(all_fields) + [prediction_value]],
                }
            ]
        }

        class MockHrefDefs:
            def get_deployment_predictions_href(self, dep_id):
                return f"https://mock.ml.cloud.ibm.com/ml/v4/deployments/{dep_id}/predictions"

        class MockHttpxResponse:
            status_code = 200
            url = "https://mock/"
            def json(self): return wml_response

        class MockHttpxClient:
            def post(self, url, *, json, params, headers):
                return MockHttpxResponse()

        class MockDeployments:
            @staticmethod
            def _handle_response(expected_code, op_name, raw):
                return raw.json()

        class MockAPIClient:
            _href_definitions = MockHrefDefs()
            httpx_client      = MockHttpxClient()

            def __init__(self, credentials, project_id=None):
                pass

            def _params(self):
                return {"version": "2024-05-31", "project_id": "mock-project"}

            def _get_headers(self):
                return {"Authorization": "Bearer mock-token"}

        return MockAPIClient, MockDeployments

    def test_score_returns_correct_float(self, monkeypatch):
        # Patch env vars so credential checks pass
        monkeypatch.setattr(flask_app, "WML_CREDENTIALS",
                            {"apikey": "test-key", "url": "https://test.ml.cloud.ibm.com"})
        monkeypatch.setattr(flask_app, "PROJECT_ID",    "test-project")
        monkeypatch.setattr(flask_app, "DEPLOYMENT_ID", "test-deployment")

        # Inject mock APIClient and Deployments into the ibm_watsonx_ai stubs.
        # Mock returns 742880.0 N (raw model output); app converts to kN → 742.88.
        MockAPIClient, MockDeployments = self._make_mock_client(742880.0)
        _wml_stub.APIClient      = MockAPIClient
        _dep_stub.Deployments    = MockDeployments

        result = score_with_wml(DEFAULTS)
        assert isinstance(result, float)
        assert abs(result - 742.88) < 1e-6

    def test_score_with_bad_response_raises_runtime_error(self, monkeypatch):
        monkeypatch.setattr(flask_app, "WML_CREDENTIALS",
                            {"apikey": "test-key", "url": "https://test.ml.cloud.ibm.com"})
        monkeypatch.setattr(flask_app, "PROJECT_ID",    "test-project")
        monkeypatch.setattr(flask_app, "DEPLOYMENT_ID", "test-deployment")

        class BadHttpxResponse:
            status_code = 200
            url = "https://mock/"
            def json(self): return {"unexpected_key": []}

        class BadHttpxClient:
            def post(self, url, *, json, params, headers):
                return BadHttpxResponse()

        class BadDeployments:
            @staticmethod
            def _handle_response(expected_code, op_name, raw):
                return raw.json()

        class BadClient:
            _href_definitions = type("H", (), {
                "get_deployment_predictions_href": lambda self, d: "https://mock/"
            })()
            httpx_client = BadHttpxClient()
            def __init__(self, credentials, project_id=None): pass
            def _params(self): return {"version": "2024-05-31"}
            def _get_headers(self): return {}

        _wml_stub.APIClient   = BadClient
        _dep_stub.Deployments = BadDeployments

        with pytest.raises(RuntimeError, match="Unexpected WML response structure"):
            score_with_wml(DEFAULTS)

    def test_score_missing_api_key_raises_runtime_error(self, monkeypatch):
        monkeypatch.setattr(flask_app, "WML_CREDENTIALS", {"apikey": "", "url": ""})
        with pytest.raises(RuntimeError, match="IBM_API_KEY is not set"):
            score_with_wml(DEFAULTS)

    def test_score_missing_project_id_raises_runtime_error(self, monkeypatch):
        monkeypatch.setattr(flask_app, "WML_CREDENTIALS",
                            {"apikey": "key", "url": "https://test.ml.cloud.ibm.com"})
        monkeypatch.setattr(flask_app, "PROJECT_ID",    "")
        monkeypatch.setattr(flask_app, "DEPLOYMENT_ID", "dep")
        with pytest.raises(RuntimeError, match="PROJECT_ID is not set"):
            score_with_wml(DEFAULTS)

    def test_score_missing_deployment_id_raises_runtime_error(self, monkeypatch):
        monkeypatch.setattr(flask_app, "WML_CREDENTIALS",
                            {"apikey": "key", "url": "https://test.ml.cloud.ibm.com"})
        monkeypatch.setattr(flask_app, "PROJECT_ID",    "proj")
        monkeypatch.setattr(flask_app, "DEPLOYMENT_ID", "")
        with pytest.raises(RuntimeError, match="DEPLOYMENT_ID is not set"):
            score_with_wml(DEFAULTS)
