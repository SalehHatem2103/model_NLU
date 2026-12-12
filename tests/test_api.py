"""
SANAD NLU API - Tests
Run with: pytest tests/test_api.py -v
"""
import pytest
import json
from httpx import AsyncClient, ASGITransport
from api.main import app


@pytest.fixture
async def client():
    """Create test client."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.fixture
def api_key():
    """API key for testing (none configured in test env)."""
    return None


class TestHealth:
    """Health check tests."""

    async def test_health_endpoint(self, client):
        """Test health endpoint returns proper structure."""
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "api_version" in data
        assert "models" in data
        assert "device" in data


class TestUnderstand:
    """NLU Understanding endpoint tests."""

    @pytest.mark.parametrize("text,expected_intent", [
        # Medication intents
        ("فكرني بالدواء الساعة 8", "CREATE_MEDICATION_REMINDER"),
        ("عرض الأدوية", "GET_MEDICATIONS"),
        ("مواعيد أدويتي", "GET_MEDICATION_SCHEDULE"),
        ("سجل إني أخدت الدواء", "UPDATE_MEDICATION_STATUS"),
        # Appointment intents
        ("احجز موعد عند الدكتور أحمد بكرة", "CREATE_APPOINTMENT"),
        ("مواعيدي القادمة", "GET_APPOINTMENTS"),
        ("الغي موعدي عند الدكتور", "CANCEL_APPOINTMENT"),
        # Communication intents
        ("اتصل بابني", "CALL_CONTACT"),
        ("ابعت رسالة للدكتور", "SEND_MESSAGE"),
        # Emergency intents
        ("الحقني", "SOS"),
        # Out of scope
        ("افتح اليوتيوب", "OUT_OF_SCOPE"),
    ])
    async def test_intent_classification(self, client, text, expected_intent):
        """Test intent classification for various inputs."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": text}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == expected_intent
        assert "request_id" in data
        assert "slots" in data
        assert "status" in data

    async def test_medication_reminder_slots(self, client):
        """Test slot extraction for medication reminder."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": "فكرني بدواء الضغط الساعة 8 صباحا"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == "CREATE_MEDICATION_REMINDER"
        # Should have medication_name and time slots extracted
        assert "medication_name" in data["slots"] or "time" in data["slots"]

    async def test_appointment_slots(self, client):
        """Test slot extraction for appointment."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": "احجز عند دكتور أحمد بكرة الساعة 10"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == "CREATE_APPOINTMENT"

    async def test_sos_intent(self, client):
        """Test SOS detection."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": "الحقني مش قادر اتنفس"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == "SOS"
        assert data["status"] == "ready_for_backend"

    async def test_confirm_sos(self, client):
        """Test CONFIRM_SOS detection."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": "أنا تعبان ومش عارف أكمل"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == "CONFIRM_SOS"
        assert data["status"] == "confirmation_required"

    async def test_out_of_scope(self, client):
        """Test OUT_OF_SCOPE detection."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": "احجز لي طيارة لبكرة"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == "OUT_OF_SCOPE"
        assert data["status"] == "out_of_scope"

    async def test_unclear(self, client):
        """Test UNCLEAR for ambiguous input."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": "السلام عليكم"}
        )
        assert response.status_code == 200
        data = response.json()
        # Could be UNCLEAR or OUT_OF_SCOPE depending on model
        assert data["intent"] in ["UNCLEAR", "OUT_OF_SCOPE"]

    async def test_empty_text_error(self, client):
        """Test empty text returns error."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={"text": ""}
        )
        assert response.status_code == 422  # Validation error

    async def test_missing_text_error(self, client):
        """Test missing text field returns error."""
        response = await client.post(
            "/api/v1/nlu/understand",
            json={}
        )
        assert response.status_code == 422


class TestRender:
    """Response Rendering endpoint tests."""

    async def test_render_medication_list_success(self, client):
        """Test rendering medication list with success."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "GET_MEDICATIONS",
                "slots": {},
                "backend_result": {
                    "status": "success",
                    "data": [
                        {"name": "دواء الضغط", "dosage": "10mg", "times": ["8 صباحا"]},
                        {"name": "دواء السكر", "dosage": "500mg", "times": ["8 صباحا", "8 مساء"]}
                    ]
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["intent"] == "GET_MEDICATIONS"
        assert "قائمة أدويتك" in data["response"]
        assert "دواء الضغط" in data["response"]
        assert data["status"] == "success"

    async def test_render_medication_list_empty(self, client):
        """Test rendering empty medication list."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "GET_MEDICATIONS",
                "slots": {},
                "backend_result": {
                    "status": "success",
                    "data": []
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "مفيش أدوية" in data["response"]
        assert data["status"] == "empty"

    async def test_render_medication_list_failed(self, client):
        """Test rendering medication list with backend failure."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "GET_MEDICATIONS",
                "slots": {},
                "backend_result": {
                    "status": "failed"
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "خطأ" in data["response"]
        assert data["status"] == "failed"

    async def test_render_send_message_missing_info(self, client):
        """Test rendering send message with missing information."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "SEND_MESSAGE",
                "slots": {"contact_name": "الدكتور"},
                "backend_result": {"status": "success"}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "لمن تريد" in data["response"]  # Followup question

    async def test_render_send_message_success(self, client):
        """Test rendering successful message send."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "SEND_MESSAGE",
                "slots": {
                    "contact_name": "الدكتور أحمد",
                    "message_preview": "متى موعدي؟"
                },
                "backend_result": {"status": "success"}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "تم إرسال" in data["response"]
        assert "الدكتور أحمد" in data["response"]
        assert data["status"] == "success"

    async def test_render_appointment_success(self, client):
        """Test rendering successful appointment creation."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "CREATE_APPOINTMENT",
                "slots": {
                    "doctor_name": "د. أحمد",
                    "date_time": "بكرة 10 الصبح"
                },
                "backend_result": {"status": "success"}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "تم حجز" in data["response"]
        assert "د. أحمد" in data["response"]
        assert data["status"] == "success"

    async def test_render_sos(self, client):
        """Test rendering SOS response."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "SOS",
                "slots": {},
                "backend_result": {"status": "success", "emergency_number": "123"}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "طوارئ" in data["response"]
        assert data["status"] == "success"

    async def test_render_invalid_intent(self, client):
        """Test rendering with invalid intent."""
        response = await client.post(
            "/api/v1/responses/render",
            json={
                "intent": "INVALID_INTENT",
                "slots": {},
                "backend_result": {"status": "success"}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "عذراً" in data["response"]


class TestIntents:
    """Intents listing endpoint tests."""

    async def test_list_intents(self, client):
        """Test listing all intents."""
        response = await client.get("/api/v1/intents")
        assert response.status_code == 200
        data = response.json()
        assert "intents" in data
        assert len(data["intents"]) > 10  # Should have all 13 intents

        # Check structure
        for intent in data["intents"]:
            assert "intent" in intent
            assert "category" in intent
            assert "has_template" in intent
            assert "required_slots" in intent


class TestRoot:
    """Root endpoint tests."""

    async def test_root(self, client):
        """Test root endpoint."""
        response = await client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data