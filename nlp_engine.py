import nltk
from textblob import TextBlob
import re
from typing import Dict, List, Tuple

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

from nltk.sentiment import SentimentIntensityAnalyzer


class EmotiVoiceNLP:
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        self.sarcasm_indicators = [
            'yeah right', 'sure', 'obviously', 'totally', 'absolutely',
            'oh great', 'wonderful', 'brilliant', 'fantastic', 'amazing',
            'oh wow', 'shocking'
        ]
        
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        vader_scores = self.sia.polarity_scores(text)
        
        return {
            'polarity': polarity,
            'subjectivity': subjectivity,
            'positive': vader_scores['pos'],
            'neutral': vader_scores['neu'],
            'negative': vader_scores['neg'],
            'compound': vader_scores['compound']
        }
    
    def detect_emotion(self, text: str) -> str:
        sentiment = self.analyze_sentiment(text)
        compound = sentiment['compound']
        
        text_lower = text.lower()
        
        excited_words = ['!', 'wow', 'amazing', 'awesome', 'incredible', 'fantastic']
        angry_words = ['hate', 'angry', 'furious', 'mad', 'terrible', 'awful']
        calm_words = ['calm', 'peaceful', 'serene', 'gentle', 'soft']
        
        exclamation_count = text.count('!')
        question_count = text.count('?')
        
        if any(word in text_lower for word in angry_words) or compound < -0.5:
            return 'angry'
        elif exclamation_count >= 2 or any(word in text_lower for word in excited_words):
            if compound > 0.3:
                return 'excited'
        elif any(word in text_lower for word in calm_words):
            return 'calm'
        elif compound > 0.1 and compound < 0.5:
            return 'formal'
        elif compound <= 0.1 and compound >= -0.1:
            return 'narrator'
        else:
            return 'calm'
    
    def detect_sarcasm(self, text: str) -> bool:
        text_lower = text.lower()
        
        for indicator in self.sarcasm_indicators:
            if indicator in text_lower:
                return True
        
        sentiment = self.analyze_sentiment(text)
        if sentiment['compound'] > 0.5 and any(word in text_lower for word in ['but', 'however', 'although']):
            return True
        
        return False
    
    def predict_stress_words(self, text: str) -> List[Tuple[str, bool]]:
        blob = TextBlob(text)
        words = blob.words
        
        stressed_words = []
        
        for i, word in enumerate(words):
            is_stressed = False
            
            if word.isupper() and len(word) > 1:
                is_stressed = True
            elif word in ['very', 'really', 'extremely', 'absolutely', 'never', 'always']:
                is_stressed = True
            elif i == 0:
                is_stressed = True
            
            stressed_words.append((str(word), is_stressed))
        
        return stressed_words
    
    def predict_pauses(self, text: str) -> List[Dict]:
        pauses = []
        
        comma_positions = [m.start() for m in re.finditer(',', text)]
        for pos in comma_positions:
            pauses.append({'position': pos, 'type': 'comma', 'duration': 0.3})
        
        period_positions = [m.start() for m in re.finditer(r'[.!?]', text)]
        for pos in period_positions:
            pauses.append({'position': pos, 'type': 'sentence_end', 'duration': 0.6})
        
        semicolon_positions = [m.start() for m in re.finditer(';', text)]
        for pos in semicolon_positions:
            pauses.append({'position': pos, 'type': 'semicolon', 'duration': 0.4})
        
        return sorted(pauses, key=lambda x: x['position'])
    
    def preprocess_text(self, text: str) -> str:
        text = text.strip()
        
        text = re.sub(r'\s+', ' ', text)
        
        text = re.sub(r'\.{3,}', '...', text)
        
        return text
    
    def get_emotion_description(self, emotion: str) -> str:
        descriptions = {
            'calm': 'Peaceful, gentle, and soothing tone',
            'formal': 'Professional, neutral, and clear tone',
            'narrator': 'Story-telling, engaging, and measured tone',
            'kid': 'Playful, energetic, and enthusiastic tone',
            'angry': 'Intense, forceful, and emphatic tone',
            'excited': 'Enthusiastic, energetic, and upbeat tone',
            'whisper': 'Soft, quiet, and intimate tone'
        }
        return descriptions.get(emotion, 'Neutral tone')
    
    def analyze_text_complexity(self, text: str) -> Dict:
        blob = TextBlob(text)
        
        word_count = len(blob.words)
        sentence_count = len(blob.sentences)
        
        avg_word_length = sum(len(word) for word in blob.words) / max(word_count, 1)
        avg_sentence_length = word_count / max(sentence_count, 1)
        
        return {
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_word_length': round(avg_word_length, 2),
            'avg_sentence_length': round(avg_sentence_length, 2),
            'complexity': 'Simple' if avg_word_length < 5 else 'Moderate' if avg_word_length < 7 else 'Complex'
        }
