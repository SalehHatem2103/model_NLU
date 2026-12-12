"""
SANAD NLU - Full Pipeline Integration
======================================
End-to-end pipeline: ASR -> NLU -> Conversation Manager -> TTS
"""

import os
import json
import tempfile
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path

# Import SANAD components
from nlu_router import route
from conversation_manager import ConversationManager, create_conversation_manager
from response_templates import format_response, SANADIntent
from tts_integration import TTSManager, TTSConfig, TTSBackend, speak


@dataclass
class PipelineConfig:
    """Configuration for the SANAD pipeline."""
    # ASR settings
    asr_model: str = "whisper-small"  # or "whisper-large-v3"
    asr_language: str = "arabic"
    asr_device: str = "cuda"  # or "cpu"

    # NLU settings (already configured in nlu_router)
    nlu_confidence_threshold: float = 0.5

    # Conversation settings
    session_timeout: float = 300.0  # 5 minutes

    # TTS settings
    tts_backend: TTSBackend = TTSBackend.MMS_TTS
    tts_language: str = "ar"
    tts_speed: float = 1.0

    # User data (loaded from backend/database)
    user_profile: Dict[str, Any] = field(default_factory=dict)
    user_data: Dict[str, Any] = field(default_factory=dict)


class SANADPipeline:
    """
    Full SANAD voice assistant pipeline.

    Flow:
    1. Audio input -> ASR (Whisper) -> Text
    2. Text -> NLU Router -> Intent + slots
    3. Intent + slots -> Conversation Manager -> Response text + state
    4. Response text -> TTS -> Audio output
    """

    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.conversation_manager: Optional[ConversationManager] = None
        self.tts_manager: Optional[TTSManager] = None
        self._asr_model = None
        self._asr_processor = None
        self.session_id: Optional[str] = None

    def initialize(self) -> bool:
        """Initialize all components."""
        print("Initializing SANAD pipeline...")

        # Initialize conversation manager
        self.conversation_manager = create_conversation_manager(
            user_profile=self.config.user_profile,
            user_data=self.config.user_data
        )

        # Initialize TTS
        tts_config = TTSConfig(
            backend=self.config.tts_backend,
            language=self.config.tts_language,
            speed=self.config.tts_speed
        )
        self.tts_manager = TTSManager(tts_config)
        if not self.tts_manager.initialize():
            print("WARNING: TTS initialization failed")

        # Initialize ASR (lazy - only when needed)
        self._asr_model = None

        print("SANAD pipeline initialized")
        return True

    def _load_asr(self):
        """Load ASR model (Whisper)."""
        if self._asr_model is not None:
            return

        try:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
            import torch

            model_name = f"openai/{self.config.asr_model}"
            print(f"Loading ASR model: {model_name}")

            self._asr_processor = WhisperProcessor.from_pretrained(model_name)
            self._asr_model = WhisperForConditionalGeneration.from_pretrained(model_name)

            device = self.config.asr_device if torch.cuda.is_available() else "cpu"
            self._asr_model = self._asr_model.to(device)
            self._asr_model.eval()

            print(f"ASR loaded on {device}")
        except Exception as e:
            print(f"ASR load failed: {e}")
            self._asr_model = None
            self._asr_processor = None

    def transcribe(self, audio_path: str) -> Optional[str]:
        """
        Transcribe audio file to text using Whisper.

        Args:
            audio_path: Path to audio file (wav, mp3, etc.)

        Returns:
            Transcribed text, or None on failure
        """
        self._load_asr()

        if self._asr_model is None:
            print("ASR not available")
            return None

        try:
            import librosa
            import torch

            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000, mono=True)

            # Process
            inputs = self._asr_processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt"
            ).to(self._asr_model.device)

            # Generate
            with torch.no_grad():
                predicted_ids = self._asr_model.generate(
                    inputs.input_features,
                    language=self.config.asr_language,
                    task="transcribe"
                )

            # Decode
            transcription = self._asr_processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0]

            return transcription.strip()

        except Exception as e:
            print(f"Transcription failed: {e}")
            return None

    def process_text(self, text: str) -> Dict[str, Any]:
        """
        Process text through NLU + Conversation Manager.

        Args:
            text: User input text

        Returns:
            Pipeline result with intent, response, state, etc.
        """
        if self.conversation_manager is None:
            self.initialize()

        # Process through conversation manager (includes NLU)
        result = self.conversation_manager.process(text)

        # Add pipeline metadata
        result["pipeline"] = {
            "asr_text": text,
            "tts_ready": True,
        }

        return result

    def synthesize_response(self, text: str, output_path: str = None) -> Optional[str]:
        """
        Convert response text to speech.

        Args:
            text: Response text
            output_path: Optional output file path

        Returns:
            Path to audio file, or None on failure
        """
        if self.tts_manager is None:
            return None

        return self.tts_manager.synthesize(text, output_path)

    def process_audio(self, audio_path: str, output_audio_path: str = None) -> Dict[str, Any]:
        """
        Full pipeline: Audio -> ASR -> NLU -> Conversation -> TTS -> Audio.

        Args:
            audio_path: Input audio file
            output_audio_path: Optional output audio file path

        Returns:
            Complete pipeline result
        """
        # Step 1: ASR
        print(f"Transcribing: {audio_path}")
        text = self.transcribe(audio_path)
        if not text:
            return {
                "success": False,
                "error": "ASR failed",
                "asr_text": "",
            }

        print(f"ASR: {text}")

        # Step 2+3: NLU + Conversation
        result = self.process_text(text)

        # Step 4: TTS
        response_text = result.get("response", "")
        if response_text and self.tts_manager:
            print(f"Synthesizing: {response_text[:50]}...")
            audio_out = self.synthesize_response(response_text, output_audio_path)
            result["output_audio"] = audio_out
            result["tts_success"] = audio_out is not None
        else:
            result["output_audio"] = None
            result["tts_success"] = False

        result["success"] = True
        result["asr_text"] = text

        return result

    def start_session(self, session_id: str = None):
        """Start a new conversation session."""
        self.session_id = session_id
        if self.conversation_manager:
            self.conversation_manager.context.session_id = session_id or ""

    def end_session(self):
        """End current session."""
        if self.conversation_manager:
            self.conversation_manager.reset()
        self.session_id = None

    def get_session_info(self) -> Dict[str, Any]:
        """Get current session info."""
        if self.conversation_manager:
            return self.conversation_manager.get_session_info()
        return {}


# ============================================================
# INTERACTIVE CLI
# ============================================================

def run_interactive_cli(pipeline: SANADPipeline):
    """Run interactive text-based CLI for testing."""
    print("\n=== SANAD Interactive CLI ===")
    print("Commands: 'exit'/'quit' to quit, 'reset' to reset session, 'audio <path>' to process audio")
    print("Type your message:\n")

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "خروج"):
            break

        if user_input.lower() == "reset":
            pipeline.conversation_manager.reset()
            print("Session reset")
            continue

        if user_input.lower().startswith("audio "):
            audio_path = user_input[6:].strip()
            if os.path.exists(audio_path):
                result = pipeline.process_audio(audio_path)
                print(f"ASR: {result.get('asr_text', '')}")
                print(f"Response: {result.get('response', '')}")
                print(f"Audio output: {result.get('output_audio', 'failed')}")
            else:
                print(f"File not found: {audio_path}")
            continue

        # Process text
        result = pipeline.process_text(user_input)
        print(f"Intent: {result['intent']} | State: {result['state']}")
        print(f"Response: {result['response']}")

        # Optionally synthesize
        if result.get("tts_ready") and pipeline.tts_manager:
            audio_out = pipeline.synthesize_response(result["response"])
            if audio_out:
                print(f"[TTS: {audio_out}]")


if __name__ == "__main__":
    # Quick test
    print("=== SANAD Pipeline Test ===\n")

    config = PipelineConfig(
        user_data={
            "medications": [{"name": "دواء الضغط", "time": "08:00"}],
            "contacts": [{"name": "ابني أحمد", "phone": "01012345678"}],
            "doctors": [{"name": "د. أحمد علي", "specialty": "قلب"}],
        }
    )

    pipeline = SANADPipeline(config)
    pipeline.initialize()

    # Test text processing
    test_inputs = [
        "نبهني اخد الدواء الساعة 8",
        "دواء الضغط",
        "يومياً",
        "احجز لي عند دكتور أحمد",
        "غداً الساعة 10",
        "نعم",
    ]

    print("\n--- Text Processing Test ---")
    for text in test_inputs:
        print(f"\nUser: {text}")
        result = pipeline.process_text(text)
        print(f"  Intent: {result['intent']} | State: {result['state']}")
        print(f"  Response: {result['response']}")
        print(f"  Slots: {result['slots_filled']}")

    # Test TTS
    print("\n--- TTS Test ---")
    test_response = "مرحباً، تم تعيين تذكير لدواء الضغط في الساعة 8 صباحاً يومياً."
    audio_path = pipeline.synthesize_response(test_response)
    if audio_path:
        print(f"TTS output: {audio_path}")
    else:
        print("TTS failed (check dependencies)")

    print("\n=== Test Complete ===")