"""
SANAD NLU - TTS Integration
============================
Integrates pretrained Arabic TTS models for voice output.
Supports multiple backends with fallback.
"""

import os
import torch
import tempfile
import subprocess
from typing import Optional, Literal
from pathlib import Path
from dataclasses import dataclass
from enum import Enum


class TTSBackend(str, Enum):
    """Available TTS backends."""
    MMS_TTS = "mms_tts"           # Facebook MMS-TTS (multilingual, supports Arabic)
    SILERO = "silero"              # Silero TTS (supports Arabic)
    COQUI_TTS = "coqui_tts"        # Coqui TTS (XTTS v2, supports Arabic)
    EDGE_TTS = "edge_tts"          # Microsoft Edge TTS (cloud, high quality)
    PYTTSX3 = "pyttsx3"            # System TTS (offline, lower quality)


@dataclass
class TTSConfig:
    """TTS configuration."""
    backend: TTSBackend = TTSBackend.MMS_TTS
    language: str = "ar"           # Arabic
    speaker: Optional[str] = None  # Speaker ID for multi-speaker models
    speed: float = 1.0             # Speech rate
    output_format: str = "wav"     # Output format
    sample_rate: int = 16000       # Sample rate


class TTSManager:
    """
    Manages TTS synthesis with multiple backend support.
    Automatically falls back if primary backend fails.
    """

    def __init__(self, config: TTSConfig = None):
        self.config = config or TTSConfig()
        self._model = None
        self._tokenizer = None
        self._initialized = False
        self._backend_order = [
            TTSBackend.MMS_TTS,
            TTSBackend.SILERO,
            TTSBackend.COQUI_TTS,
            TTSBackend.EDGE_TTS,
            TTSBackend.PYTTSX3,
        ]

    def initialize(self) -> bool:
        """Initialize the TTS backend."""
        if self._initialized:
            return True

        for backend in self._backend_order:
            if self._try_init_backend(backend):
                self.config.backend = backend
                self._initialized = True
                print(f"TTS initialized with backend: {backend.value}")
                return True

        print("WARNING: No TTS backend available")
        return False

    def _try_init_backend(self, backend: TTSBackend) -> bool:
        """Try to initialize a specific backend."""
        try:
            if backend == TTSBackend.MMS_TTS:
                return self._init_mms_tts()
            elif backend == TTSBackend.SILERO:
                return self._init_silero()
            elif backend == TTSBackend.COQUI_TTS:
                return self._init_coqui_tts()
            elif backend == TTSBackend.EDGE_TTS:
                return self._init_edge_tts()
            elif backend == TTSBackend.PYTTSX3:
                return self._init_pyttsx3()
        except Exception as e:
            print(f"Backend {backend.value} init failed: {e}")
        return False

    def _init_mms_tts(self) -> bool:
        """Initialize Facebook MMS-TTS (multilingual, supports Arabic)."""
        try:
            from transformers import VitsModel, AutoTokenizer
            # MMS-TTS multilingual model (supports 100+ languages including Arabic)
            model_name = "facebook/mms-tts"
            self._model = VitsModel.from_pretrained(model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model.eval()
            return True
        except Exception as e:
            print(f"MMS-TTS init failed: {e}")
            return False

    def _init_silero(self) -> bool:
        """Initialize Silero TTS (supports Arabic)."""
        try:
            import torch
            # Silero models are loaded via torch.hub
            self._model, self._tokenizer = torch.hub.load(
                repo_or_dir='snakers4/silero-models',
                model='silero_tts',
                language='ar',
                speaker='v3_ar',
                trust_repo=True
            )
            return True
        except Exception as e:
            print(f"Silero init failed: {e}")
            return False

    def _init_coqui_tts(self) -> bool:
        """Initialize Coqui TTS (XTTS v2 supports Arabic)."""
        try:
            from TTS.api import TTS
            # XTTS v2 is multilingual including Arabic
            self._model = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
            return True
        except Exception as e:
            print(f"Coqui TTS init failed: {e}")
            return False

    def _init_edge_tts(self) -> bool:
        """Initialize Edge TTS (cloud-based, requires internet)."""
        try:
            import edge_tts
            # Just verify the module loads
            self._model = edge_tts
            return True
        except Exception as e:
            print(f"Edge TTS init failed: {e}")
            return False

    def _init_pyttsx3(self) -> bool:
        """Initialize pyttsx3 (system TTS)."""
        try:
            import pyttsx3
            self._model = pyttsx3.init()
            # Try to set Arabic voice if available
            voices = self._model.getProperty('voices')
            for v in voices:
                if 'ar' in v.id.lower() or 'arabic' in v.name.lower():
                    self._model.setProperty('voice', v.id)
                    break
            return True
        except Exception as e:
            print(f"pyttsx3 init failed: {e}")
            return False

    def synthesize(self, text: str, output_path: Optional[str] = None) -> Optional[str]:
        """
        Synthesize speech from text.

        Args:
            text: Arabic text to synthesize
            output_path: Optional output file path (creates temp if None)

        Returns:
            Path to generated audio file, or None on failure
        """
        if not self._initialized:
            if not self.initialize():
                return None

        if output_path is None:
            output_path = tempfile.mktemp(suffix=f".{self.config.output_format}")

        try:
            if self.config.backend == TTSBackend.MMS_TTS:
                return self._synthesize_mms_tts(text, output_path)
            elif self.config.backend == TTSBackend.SILERO:
                return self._synthesize_silero(text, output_path)
            elif self.config.backend == TTSBackend.COQUI_TTS:
                return self._synthesize_coqui_tts(text, output_path)
            elif self.config.backend == TTSBackend.EDGE_TTS:
                return self._synthesize_edge_tts(text, output_path)
            elif self.config.backend == TTSBackend.PYTTSX3:
                return self._synthesize_pyttsx3(text, output_path)
        except Exception as e:
            print(f"Synthesis failed: {e}")
            # Try fallback
            return self._fallback_synthesize(text, output_path)

        return None

    def _synthesize_mms_tts(self, text: str, output_path: str) -> str:
        """Synthesize using MMS-TTS."""
        import torchaudio

        inputs = self._tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = self._model(**inputs).waveform

        # Save audio
        torchaudio.save(output_path, output, self.config.sample_rate)
        return output_path

    def _synthesize_silero(self, text: str, output_path: str) -> str:
        """Synthesize using Silero."""
        import torchaudio

        # Silero uses apply_tts
        audio = self._model.apply_tts(
            texts=[text],
            speaker=self.config.speaker or 'v3_ar',
            sample_rate=self.config.sample_rate
        )[0]

        torchaudio.save(output_path, audio.unsqueeze(0), self.config.sample_rate)
        return output_path

    def _synthesize_coqui_tts(self, text: str, output_path: str) -> str:
        """Synthesize using Coqui TTS."""
        self._model.tts_to_file(
            text=text,
            file_path=output_path,
            language="ar",
            speaker=self.config.speaker,
            speed=self.config.speed
        )
        return output_path

    def _synthesize_edge_tts(self, text: str, output_path: str) -> str:
        """Synthesize using Edge TTS (async)."""
        import asyncio
        import edge_tts

        async def _synth():
            communicate = edge_tts.Communicate(
                text,
                voice="ar-SA-ZariyahNeural"  # Arabic Saudi female voice
            )
            await communicate.save(output_path)

        asyncio.run(_synth())
        return output_path

    def _synthesize_pyttsx3(self, text: str, output_path: str) -> str:
        """Synthesize using pyttsx3."""
        self._model.save_to_file(text, output_path)
        self._model.runAndWait()
        return output_path

    def _fallback_synthesize(self, text: str, output_path: str) -> Optional[str]:
        """Try fallback backends."""
        for backend in self._backend_order:
            if backend == self.config.backend:
                continue
            print(f"Trying fallback: {backend.value}")
            if self._try_init_backend(backend):
                self.config.backend = backend
                return self.synthesize(text, output_path)
        return None

    def synthesize_streaming(self, text: str, chunk_callback):
        """
        Synthesize with streaming callback (for real-time playback).
        Not all backends support this.
        """
        # For now, synthesize to file and stream chunks
        output_path = self.synthesize(text)
        if output_path:
            import soundfile as sf
            data, sr = sf.read(output_path, dtype='float32')
            chunk_size = sr // 10  # 100ms chunks
            for i in range(0, len(data), chunk_size):
                chunk_callback(data[i:i+chunk_size])
        return output_path


# ============================================================
# CONVENIENCE FUNCTIONS
# ============================================================

_default_manager: Optional[TTSManager] = None

def get_tts_manager(config: TTSConfig = None) -> TTSManager:
    """Get or create default TTS manager."""
    global _default_manager
    if _default_manager is None:
        _default_manager = TTSManager(config)
    return _default_manager

def speak(text: str, output_path: str = None, config: TTSConfig = None) -> Optional[str]:
    """Convenience function to synthesize speech."""
    manager = get_tts_manager(config)
    return manager.synthesize(text, output_path)


# ============================================================
# REQUIREMENTS CHECK
# ============================================================

def check_tts_dependencies() -> Dict[str, bool]:
    """Check which TTS backends are available."""
    deps = {}

    # MMS-TTS
    try:
        import transformers
        import torchaudio
        deps['mms_tts'] = True
    except ImportError:
        deps['mms_tts'] = False

    # Silero
    try:
        import torch
        deps['silero'] = True
    except ImportError:
        deps['silero'] = False

    # Coqui TTS
    try:
        import TTS
        deps['coqui_tts'] = True
    except ImportError:
        deps['coqui_tts'] = False

    # Edge TTS
    try:
        import edge_tts
        deps['edge_tts'] = True
    except ImportError:
        deps['edge_tts'] = False

    # pyttsx3
    try:
        import pyttsx3
        deps['pyttsx3'] = True
    except ImportError:
        deps['pyttsx3'] = False

    return deps


if __name__ == "__main__":
    print("=== TTS Integration Test ===\n")

    # Check dependencies
    deps = check_tts_dependencies()
    print("Available backends:")
    for backend, available in deps.items():
        print(f"  {backend}: {'✓' if available else '✗'}")

    print("\nInitializing TTS manager...")
    manager = TTSManager()
    if manager.initialize():
        print(f"Active backend: {manager.config.backend.value}")

        # Test synthesis
        test_text = "مرحباً، أنا مساعدك الصوتي ساناد. كيف يمكنني مساعدتك اليوم؟"
        print(f"\nSynthesizing: {test_text}")

        output = manager.synthesize(test_text)
        if output:
            print(f"Audio saved to: {output}")

            # Play if possible
            try:
                import sounddevice as sd
                import soundfile as sf
                data, sr = sf.read(output)
                print(f"Playing audio ({len(data)/sr:.1f}s)...")
                sd.play(data, sr)
                sd.wait()
            except:
                print("Audio playback not available (install sounddevice)")
        else:
            print("Synthesis failed")
    else:
        print("No TTS backend available")
        print("Install one of: transformers+torchaudio, silero, TTS, edge-tts, pyttsx3")