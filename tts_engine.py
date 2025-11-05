import os
import tempfile
from gtts import gTTS
import numpy as np
import soundfile as sf
from typing import Optional, Dict, Tuple, Any
import io


class EmotiVoiceTTS:
    def __init__(self):
        self.supported_languages = {
            'English': 'en',
            'Hindi': 'hi',
            'Hinglish': 'en'
        }
        
        self.emotion_configs = {
            'calm': {'speed': 0.85, 'pitch_shift': -2},
            'formal': {'speed': 0.95, 'pitch_shift': 0},
            'narrator': {'speed': 0.90, 'pitch_shift': -1},
            'kid': {'speed': 1.15, 'pitch_shift': 4},
            'angry': {'speed': 1.10, 'pitch_shift': 3},
            'excited': {'speed': 1.20, 'pitch_shift': 5},
            'whisper': {'speed': 0.80, 'pitch_shift': -3}
        }
    
    def generate_speech(
        self, 
        text: str, 
        language: str = 'English',
        emotion: str = 'calm',
        speed: float = 1.0,
        pitch_shift: float = 0.0
    ) -> Dict[str, Any]:
        if not text or text.strip() == '':
            raise ValueError("Text cannot be empty")
        
        lang_code = self.supported_languages.get(language, 'en')
        
        emotion_config = self.emotion_configs.get(emotion, self.emotion_configs['calm'])
        
        final_speed = speed * emotion_config['speed']
        final_pitch = pitch_shift + emotion_config['pitch_shift']
        
        tts = gTTS(text=text, lang=lang_code, slow=False)
        
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
        temp_file.close()
        
        tts.save(temp_file.name)
        
        return {
            'audio_path': temp_file.name,
            'final_speed': final_speed,
            'final_pitch': final_pitch
        }
    
    def text_to_speech_advanced(
        self,
        text: str,
        language: str = 'English',
        emotion: str = 'calm',
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        clarity: float = 1.0,
        warmth: float = 0.5
    ) -> Dict[str, Any]:
        audio_result = self.generate_speech(text, language, emotion, speed, pitch_shift)
        
        return audio_result
    
    def get_emotion_parameters(self, emotion: str) -> Dict[str, float]:
        return self.emotion_configs.get(emotion, self.emotion_configs['calm'])
    
    def validate_text(self, text: str) -> Tuple[bool, str]:
        if not text or text.strip() == '':
            return False, "Text cannot be empty"
        
        if len(text) > 5000:
            return False, "Text is too long (max 5000 characters)"
        
        return True, "Valid"
    
    def estimate_duration(self, text: str, speed: float = 1.0) -> float:
        words = len(text.split())
        base_wpm = 150
        adjusted_wpm = base_wpm * speed
        duration_minutes = words / adjusted_wpm
        return duration_minutes * 60
