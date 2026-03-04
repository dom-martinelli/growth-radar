"""
fhir/client.py — SMART on FHIR patient data fetcher.

What SMART on FHIR is doing here:
  - FHIR (Fast Healthcare Interoperability Resources) is the standard data model
    used by all major EHRs (Epic, Cerner, etc.) to represent clinical data.
  - SMART is the OAuth2-based authorization layer on top.
  - This client fetches Observation (height/weight/labs), MedicationRequest,
    Condition, and DocumentReference (clinical notes) resources for a patient.
  - In production you'd swap FHIR_BASE_URL for your institution's Epic endpoint
    and add the OAuth dance. For now it hits the public HAPI test server.

The key output is PatientContext — a clean Pydantic model that feeds into
the DSPy pipeline. Everything upstream of this can change (real EHR, CSV,
manual entry) without touching the pipeline.
"""

from __future__ import annotations

import os
import requests
from datetime import datetime, date
from typing import Optional

from pydantic import BaseModel, Field

# ── Data models ───────────────────────────────────────────────────────────────

class GrowthMeasurement(BaseModel):
    date: date
    height_cm: float
    weight_kg: float
    age_years: float

class LabResult(BaseModel):
    name: str          # e.g. "TSH", "tTG-IgA"
    value: float
    unit: str
    date: date
    flag: Optional[str] = None   # "H", "L", "HH", etc.

class PatientContext(BaseModel):
    """
    Canonical input object for the GrowthRadar pipeline.
    Created either from FHIR resources or from a synthetic vignette dict.
    """
    # Demographics
    patient_id: str
    age_years: float
    sex: str                      # "female" | "male"
    race_ethnicity: str           # e.g. "Asian-American", "Black/African American"
    gestational_age_weeks: Optional[float] = None

    # Growth history (sorted oldest → newest)
    growth_history: list[GrowthMeasurement] = Field(default_factory=list)

    # Current visit
    current_visit_date: date = Field(default_factory=date.today)
    current_height_cm: float = 0.0
    current_weight_kg: float = 0.0

    # Midparental target (optional — clinician-entered or derived)
    midparental_height_cm: Optional[float] = None

    # Active medications (names only for prototype)
    medications: list[str] = Field(default_factory=list)

    # Diagnoses / problem list (plain text or ICD-10)
    conditions: list[str] = Field(default_factory=list)

    # Lab results
    labs: list[LabResult] = Field(default_factory=list)

    # Unstructured clinical notes (concatenated text)
    clinical_notes: str = ""

    # ── Derived properties ────────────────────────────────────────────────────

    @property
    def height_velocity_cm_per_year(self) -> Optional[float]:
        """
        Simple two-point velocity: most recent minus second-most-recent.
        A real implementation would fit a regression line across all points.
        """
        sorted_history = sorted(self.growth_history, key=lambda m: m.date)
        if len(sorted_history) < 2:
            return None
        last  = sorted_history[-1]
        prev  = sorted_history[-2]
        delta_height = last.height_cm - prev.height_cm
        delta_years  = (last.date - prev.date).days / 365.25
        if delta_years <= 0:
            return None
        return round(delta_height / delta_years, 2)

    @property
    def on_stimulant(self) -> bool:
        stimulants = {"methylphenidate", "amphetamine", "dextroamphetamine",
                      "lisdexamfetamine", "adderall", "ritalin", "concerta",
                      "vyvanse", "focalin"}
        return any(m.lower() in stimulants for m in self.medications)

    @property
    def population_tags(self) -> list[str]:
        """
        Tags that drive RAG retrieval — which populations are most relevant
        for this patient's evidence base.
        """
        tags = [self.race_ethnicity, self.sex]
        if self.on_stimulant:
            tags.append("stimulant_growth_suppression")
        if self.gestational_age_weeks and self.gestational_age_weeks < 37:
            tags.append("preterm")
        return [t for t in tags if t]

    def summary_for_llm(self) -> str:
        """Human-readable summary injected into LLM context."""
        velocity_str = (
            f"{self.height_velocity_cm_per_year} cm/yr"
            if self.height_velocity_cm_per_year is not None
            else "insufficient data (fewer than 2 measurements)"
        )
        lab_str = (
            "\n".join(f"  - {l.name}: {l.value} {l.unit} ({l.date})" for l in self.labs)
            or "  None documented"
        )
        med_str = ", ".join(self.medications) or "None"
        cond_str = ", ".join(self.conditions) or "None documented"

        return f"""
PATIENT SUMMARY
---------------
Age: {self.age_years:.1f} years | Sex: {self.sex} | Race/Ethnicity: {self.race_ethnicity}
Current height: {self.current_height_cm} cm | Current weight: {self.current_weight_kg} kg
Height velocity: {velocity_str}
Midparental height target: {self.midparental_height_cm or 'not documented'} cm
Medications: {med_str}
Conditions: {cond_str}

Labs:
{lab_str}

Clinical notes (excerpt):
{self.clinical_notes[:600]}{"..." if len(self.clinical_notes) > 600 else ""}
""".strip()


# ── FHIR client ───────────────────────────────────────────────────────────────

class FHIRClient:
    """
    Thin wrapper around the FHIR REST API.

    Usage:
        client = FHIRClient(base_url="https://hapi.fhir.org/baseR4")
        context = client.get_patient_context("patient-id-123")

    In production with SMART OAuth:
        client = FHIRClient.from_smart_launch(launch_token, iss)
        context = client.get_patient_context(client.patient_id)
    """

    def __init__(self, base_url: str, access_token: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Accept": "application/fhir+json"}
        if access_token:
            self.headers["Authorization"] = f"Bearer {access_token}"

    @classmethod
    def from_smart_launch(cls, launch_token: str, iss: str) -> "FHIRClient":
        """
        Full SMART on FHIR OAuth2 launch sequence.
        1. Fetch capability statement to find auth/token endpoints
        2. Exchange launch_token for access_token
        3. Return authenticated client

        This is the real production path for Epic / Cerner / Cerner integration.
        For the prototype, the public HAPI server doesn't require auth, so we
        use FHIRClient(base_url=...) directly.
        """
        # Step 1: discover endpoints
        cap = requests.get(f"{iss}/metadata", headers={"Accept": "application/fhir+json"})
        cap.raise_for_status()
        security_ext = cap.json().get("rest", [{}])[0].get("security", {})
        extensions = security_ext.get("extension", [])

        auth_url, token_url = None, None
        for ext in extensions:
            if ext.get("url") == "http://fhir-registry.smarthealthit.org/StructureDefinition/oauth-uris":
                for inner in ext.get("extension", []):
                    if inner["url"] == "authorize":
                        auth_url = inner["valueUri"]
                    elif inner["url"] == "token":
                        token_url = inner["valueUri"]

        if not token_url:
            raise ValueError("Could not discover SMART token endpoint from capability statement")

        # Step 2: exchange launch token for access token
        token_resp = requests.post(token_url, data={
            "grant_type":    "authorization_code",
            "code":          launch_token,
            "client_id":     os.getenv("FHIR_CLIENT_ID", "growth_radar_prototype"),
            "redirect_uri":  os.getenv("FHIR_REDIRECT_URI", "http://localhost:8080/callback"),
        })
        token_resp.raise_for_status()
        access_token = token_resp.json()["access_token"]

        return cls(base_url=iss, access_token=access_token)

    def _get(self, path: str, params: dict = None) -> dict:
        """Raw GET against the FHIR server."""
        resp = requests.get(
            f"{self.base_url}/{path}",
            headers=self.headers,
            params=params or {},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()

    def _bundle_entries(self, bundle: dict) -> list[dict]:
        """Extract resource list from a FHIR Bundle response."""
        return [entry["resource"] for entry in bundle.get("entry", [])]

    # ── Patient demographics ──────────────────────────────────────────────────

    def _get_demographics(self, patient_id: str) -> dict:
        """Returns age_years, sex, race_ethnicity from Patient resource."""
        patient = self._get(f"Patient/{patient_id}")

        # Sex
        sex = patient.get("gender", "unknown")

        # Birth date → age
        birth_str = patient.get("birthDate", "")
        if birth_str:
            birth = datetime.strptime(birth_str, "%Y-%m-%d").date()
            age_years = (date.today() - birth).days / 365.25
        else:
            age_years = 0.0

        # Race/ethnicity — stored as FHIR extension (US Core profile)
        race_ethnicity = "not documented"
        for ext in patient.get("extension", []):
            if "us-core-race" in ext.get("url", ""):
                for sub in ext.get("extension", []):
                    if sub.get("url") == "text":
                        race_ethnicity = sub.get("valueString", "not documented")

        return {"sex": sex, "age_years": age_years, "race_ethnicity": race_ethnicity}

    # ── Growth observations ───────────────────────────────────────────────────

    def _get_growth_history(self, patient_id: str) -> tuple[list[GrowthMeasurement], float, float]:
        """
        Fetches height (8302-2) and weight (29463-7) Observations.
        Returns growth_history list, current_height_cm, current_weight_kg.
        """
        # Heights
        h_bundle = self._get("Observation", {
            "patient": patient_id,
            "code":    "8302-2",        # LOINC: body height
            "_sort":   "date",
            "_count":  "50",
        })
        heights: dict[date, float] = {}
        for obs in self._bundle_entries(h_bundle):
            dt_str = obs.get("effectiveDateTime", obs.get("effectivePeriod", {}).get("start", ""))
            if not dt_str:
                continue
            dt = datetime.fromisoformat(dt_str[:10]).date()
            val = obs.get("valueQuantity", {}).get("value")
            if val:
                heights[dt] = float(val)

        # Weights
        w_bundle = self._get("Observation", {
            "patient": patient_id,
            "code":    "29463-7",       # LOINC: body weight
            "_sort":   "date",
            "_count":  "50",
        })
        weights: dict[date, float] = {}
        for obs in self._bundle_entries(w_bundle):
            dt_str = obs.get("effectiveDateTime", obs.get("effectivePeriod", {}).get("start", ""))
            if not dt_str:
                continue
            dt = datetime.fromisoformat(dt_str[:10]).date()
            val = obs.get("valueQuantity", {}).get("value")
            if val:
                weights[dt] = float(val)

        # Pair measurements by date
        all_dates = sorted(set(heights) | set(weights))
        growth_history: list[GrowthMeasurement] = []
        for dt in all_dates:
            if dt in heights and dt in weights:
                # Compute age at measurement using first available birth date
                # (simplified — a real version would track birth date)
                growth_history.append(GrowthMeasurement(
                    date=dt,
                    height_cm=heights[dt],
                    weight_kg=weights[dt],
                    age_years=0.0,  # filled in by caller once we have birth date
                ))

        current_height = heights[max(heights)] if heights else 0.0
        current_weight = weights[max(weights)] if weights else 0.0
        return growth_history, current_height, current_weight

    # ── Medications ───────────────────────────────────────────────────────────

    def _get_medications(self, patient_id: str) -> list[str]:
        bundle = self._get("MedicationRequest", {
            "patient": patient_id,
            "status":  "active",
            "_count":  "100",
        })
        meds = []
        for med in self._bundle_entries(bundle):
            # Medication name may be inline or in a contained resource
            display = (
                med.get("medicationCodeableConcept", {})
                   .get("coding", [{}])[0]
                   .get("display", "")
            )
            if display:
                meds.append(display)
        return meds

    # ── Conditions ────────────────────────────────────────────────────────────

    def _get_conditions(self, patient_id: str) -> list[str]:
        bundle = self._get("Condition", {
            "patient":             patient_id,
            "clinical-status":     "active",
            "_count":              "100",
        })
        conditions = []
        for cond in self._bundle_entries(bundle):
            display = (
                cond.get("code", {})
                    .get("coding", [{}])[0]
                    .get("display", "")
                or cond.get("code", {}).get("text", "")
            )
            if display:
                conditions.append(display)
        return conditions

    # ── Labs ─────────────────────────────────────────────────────────────────

    GROWTH_LAB_LOINCS = {
        "4635-9":  "TSH",
        "3016-3":  "TSH",
        "14647-5": "Free T4",
        "2088-5":  "tTG-IgA",         # tissue transglutaminase IgA
        "2154-5":  "Total IgA",
        "2857-1":  "IGF-1",           # insulin-like growth factor 1
        "2986-8":  "IGF-BP3",
        "718-7":   "Hemoglobin",
        "4544-3":  "Hematocrit",
    }

    def _get_labs(self, patient_id: str) -> list[LabResult]:
        loinc_list = ",".join(self.GROWTH_LAB_LOINCS.keys())
        bundle = self._get("Observation", {
            "patient": patient_id,
            "code":    loinc_list,
            "_sort":   "-date",
            "_count":  "50",
        })
        labs = []
        seen = set()  # keep only most recent of each test
        for obs in self._bundle_entries(bundle):
            code = (
                obs.get("code", {})
                   .get("coding", [{}])[0]
                   .get("code", "")
            )
            name = self.GROWTH_LAB_LOINCS.get(code, code)
            if name in seen:
                continue
            seen.add(name)
            dt_str = obs.get("effectiveDateTime", "")
            if not dt_str:
                continue
            vq = obs.get("valueQuantity", {})
            if not vq.get("value"):
                continue
            labs.append(LabResult(
                name=name,
                value=float(vq["value"]),
                unit=vq.get("unit", ""),
                date=datetime.fromisoformat(dt_str[:10]).date(),
                flag=obs.get("interpretation", [{}])[0]
                        .get("coding", [{}])[0]
                        .get("code"),
            ))
        return labs

    # ── Clinical notes ────────────────────────────────────────────────────────

    def _get_clinical_notes(self, patient_id: str, max_chars: int = 4000) -> str:
        """
        Fetches DocumentReference resources (progress notes, visit summaries).
        Concatenates their text content up to max_chars.
        Real EHRs return CDA or plain text — we handle both.
        """
        bundle = self._get("DocumentReference", {
            "patient": patient_id,
            "status":  "current",
            "_sort":   "-date",
            "_count":  "10",
        })
        texts = []
        for doc in self._bundle_entries(bundle):
            for content in doc.get("content", []):
                attachment = content.get("attachment", {})
                # Plain text content (base64-encoded in FHIR)
                data = attachment.get("data", "")
                if data:
                    import base64
                    try:
                        texts.append(base64.b64decode(data).decode("utf-8", errors="ignore"))
                    except Exception:
                        pass
        combined = "\n\n---\n\n".join(texts)
        return combined[:max_chars]

    # ── Main public method ────────────────────────────────────────────────────

    def get_patient_context(self, patient_id: str) -> PatientContext:
        """
        Fetches all relevant FHIR resources and assembles a PatientContext.
        This is the single entry point used by the pipeline.
        """
        demographics   = self._get_demographics(patient_id)
        growth, h, w   = self._get_growth_history(patient_id)
        medications    = self._get_medications(patient_id)
        conditions     = self._get_conditions(patient_id)
        labs           = self._get_labs(patient_id)
        notes          = self._get_clinical_notes(patient_id)

        return PatientContext(
            patient_id          = patient_id,
            age_years           = demographics["age_years"],
            sex                 = demographics["sex"],
            race_ethnicity      = demographics["race_ethnicity"],
            growth_history      = growth,
            current_height_cm   = h,
            current_weight_kg   = w,
            medications         = medications,
            conditions          = conditions,
            labs                = labs,
            clinical_notes      = notes,
        )
