import numpy as np
import soundfile as sf
import librosa
from scipy import signal
from typing import Optional, Tuple
import tempfile


class AudioProcessor:
    def __init__(self):
        self.sample_rate = 22050
        
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        audio, sr = librosa.load(file_path, sr=None)
        return audio, sr
    
    def save_audio(self, audio: np.ndarray, sample_rate: int, output_path: str):
        sf.write(output_path, audio, sample_rate)
    
    def change_pitch(self, audio: np.ndarray, sample_rate: int, n_steps: float) -> np.ndarray:
        if n_steps == 0:
            return audio
        
        return librosa.effects.pitch_shift(audio, sr=sample_rate, n_steps=n_steps)
    
    def change_speed(self, audio: np.ndarray, speed_factor: float) -> np.ndarray:
        if speed_factor == 1.0:
            return audio
        
        return librosa.effects.time_stretch(audio, rate=speed_factor)
    
    def apply_reverb(self, audio: np.ndarray, sample_rate: int, room_size: float = 0.5) -> np.ndarray:
        reverb_amount = int(sample_rate * 0.1 * room_size)
        
        impulse_response = np.zeros(reverb_amount)
        impulse_response[0] = 1.0
        
        for i in range(1, reverb_amount):
            impulse_response[i] = 0.5 * impulse_response[i-1] * (1 - i/reverb_amount)
        
        reverbed = signal.fftconvolve(audio, impulse_response, mode='full')
        reverbed = reverbed[:len(audio)]
        
        reverbed = reverbed / np.max(np.abs(reverbed)) * np.max(np.abs(audio))
        
        return reverbed
    
    def apply_clarity(self, audio: np.ndarray, sample_rate: int, clarity_factor: float = 1.0) -> np.ndarray:
        if clarity_factor == 1.0:
            return audio
        
        nyquist = sample_rate // 2
        cutoff = min(8000 * clarity_factor, nyquist - 100)
        
        b, a = signal.butter(4, cutoff / nyquist, btype='low')
        filtered = signal.filtfilt(b, a, audio)
        
        return filtered
    
    def apply_warmth(self, audio: np.ndarray, sample_rate: int, warmth: float = 0.5) -> np.ndarray:
        nyquist = sample_rate // 2
        
        low_boost = warmth * 6
        
        low_freq = 300 / nyquist
        b, a = signal.butter(2, low_freq, btype='low')
        low_band = signal.filtfilt(b, a, audio)
        
        boosted = audio + low_band * (low_boost / 10)
        
        boosted = np.clip(boosted, -1.0, 1.0)
        
        return boosted
    
    def normalize_audio(self, audio: np.ndarray, target_level: float = -3.0) -> np.ndarray:
        current_level = 20 * np.log10(np.max(np.abs(audio)) + 1e-10)
        
        gain = target_level - current_level
        
        normalized = audio * (10 ** (gain / 20))
        
        normalized = np.clip(normalized, -1.0, 1.0)
        
        return normalized
    
    def apply_fade(self, audio: np.ndarray, sample_rate: int, fade_duration: float = 0.1) -> np.ndarray:
        fade_samples = int(sample_rate * fade_duration)
        
        fade_in = np.linspace(0, 1, fade_samples)
        fade_out = np.linspace(1, 0, fade_samples)
        
        audio[:fade_samples] *= fade_in
        audio[-fade_samples:] *= fade_out
        
        return audio
    
    def process_audio(
        self,
        input_path: str,
        pitch_shift: float = 0.0,
        speed_factor: float = 1.0,
        clarity: float = 1.0,
        warmth: float = 0.5,
        environment: str = 'studio'
    ) -> str:
        audio, sr = self.load_audio(input_path)
        
        if pitch_shift != 0:
            audio = self.change_pitch(audio, sr, pitch_shift)
        
        if speed_factor != 1.0:
            audio = self.change_speed(audio, speed_factor)
        
        if clarity != 1.0:
            audio = self.apply_clarity(audio, sr, clarity)
        
        if warmth != 0.5:
            audio = self.apply_warmth(audio, sr, warmth)
        
        environment_configs = {
            'studio': {'reverb': 0.0},
            'phone': {'reverb': 0.0},
            'auditorium': {'reverb': 0.7},
            'whisper': {'reverb': 0.2}
        }
        
        env_config = environment_configs.get(environment, environment_configs['studio'])
        if env_config['reverb'] > 0:
            audio = self.apply_reverb(audio, sr, env_config['reverb'])
        
        audio = self.normalize_audio(audio)
        
        audio = self.apply_fade(audio, sr)
        
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        temp_file.close()
        
        self.save_audio(audio, sr, temp_file.name)
        
        return temp_file.name
    
    def get_audio_info(self, file_path: str) -> dict:
        audio, sr = self.load_audio(file_path)
        
        duration = len(audio) / sr
        max_amplitude = np.max(np.abs(audio))
        rms = np.sqrt(np.mean(audio**2))
        
        return {
            'duration': round(duration, 2),
            'sample_rate': sr,
            'max_amplitude': round(max_amplitude, 4),
            'rms': round(rms, 4),
            'samples': len(audio)
        }
