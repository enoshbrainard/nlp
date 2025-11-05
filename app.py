import streamlit as st
import os
import tempfile
from nlp_engine import EmotiVoiceNLP
from tts_engine import EmotiVoiceTTS
from audio_processor import AudioProcessor
import time

st.set_page_config(
    page_title="EmotiVoice Transformer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'nlp_engine' not in st.session_state:
    st.session_state.nlp_engine = EmotiVoiceNLP()
if 'tts_engine' not in st.session_state:
    st.session_state.tts_engine = EmotiVoiceTTS()
if 'audio_processor' not in st.session_state:
    st.session_state.audio_processor = AudioProcessor()
if 'generated_audio' not in st.session_state:
    st.session_state.generated_audio = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None

st.title("🎙️ EmotiVoice Transformer")
st.markdown("### Next-Gen Text-to-Speech NLP System")
st.markdown("Convert text to hyper-realistic, emotion-aware speech with advanced NLP analysis")

st.sidebar.header("🎛️ Voice Controls")

emotion_mode = st.sidebar.selectbox(
    "Emotion Mode",
    ["calm", "formal", "narrator", "kid", "angry", "excited", "whisper"],
    help="Select the emotional tone for speech generation"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Audio Parameters")

pitch_shift = st.sidebar.slider(
    "Pitch Shift (semitones)",
    min_value=-12.0,
    max_value=12.0,
    value=0.0,
    step=0.5,
    help="Adjust voice pitch (-12 = lower, +12 = higher)"
)

speed_factor = st.sidebar.slider(
    "Speed",
    min_value=0.5,
    max_value=2.0,
    value=1.0,
    step=0.1,
    help="Control speech speed (0.5 = slow, 2.0 = fast)"
)

clarity = st.sidebar.slider(
    "Clarity",
    min_value=0.5,
    max_value=1.5,
    value=1.0,
    step=0.1,
    help="Adjust voice clarity and sharpness"
)

warmth = st.sidebar.slider(
    "Warmth",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.1,
    help="Add warmth to the voice (bass boost)"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Environment")

environment = st.sidebar.selectbox(
    "Acoustic Environment",
    ["studio", "phone", "auditorium", "whisper"],
    help="Simulate different acoustic environments"
)

language = st.sidebar.selectbox(
    "Language",
    ["English", "Hindi", "Hinglish"],
    help="Select the language for speech synthesis"
)

tab1, tab2, tab3 = st.tabs(["📝 Text Input", "📊 NLP Analysis", "ℹ️ About"])

with tab1:
    st.subheader("Input Text")
    
    input_method = st.radio(
        "Choose input method:",
        ["Direct Text Input", "Upload Text File"],
        horizontal=True
    )
    
    input_text = ""
    
    if input_method == "Direct Text Input":
        input_text = st.text_area(
            "Enter your text here:",
            height=200,
            placeholder="Type or paste your text here... The system will analyze sentiment, detect emotion, and generate speech with appropriate prosody.",
            help="Enter the text you want to convert to speech"
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload a text file (.txt)",
            type=['txt'],
            help="Upload a plain text file to convert to speech"
        )
        
        if uploaded_file is not None:
            input_text = uploaded_file.read().decode('utf-8')
            st.text_area("Uploaded Text:", value=input_text, height=200, disabled=True)
    
    col1, col2, col3 = st.columns([2, 2, 2])
    
    with col1:
        analyze_button = st.button("🔍 Analyze Text", type="secondary", use_container_width=True)
    
    with col2:
        generate_button = st.button("🎙️ Generate Speech", type="primary", use_container_width=True)
    
    with col3:
        auto_detect = st.checkbox("Auto-detect Emotion", value=True, help="Automatically detect emotion from text")
    
    if analyze_button and input_text:
        with st.spinner("Analyzing text..."):
            nlp_engine = st.session_state.nlp_engine
            
            preprocessed_text = nlp_engine.preprocess_text(input_text)
            sentiment = nlp_engine.analyze_sentiment(preprocessed_text)
            detected_emotion = nlp_engine.detect_emotion(preprocessed_text)
            is_sarcasm = nlp_engine.detect_sarcasm(preprocessed_text)
            stress_words = nlp_engine.predict_stress_words(preprocessed_text)
            pauses = nlp_engine.predict_pauses(preprocessed_text)
            complexity = nlp_engine.analyze_text_complexity(preprocessed_text)
            
            st.session_state.analysis_results = {
                'sentiment': sentiment,
                'detected_emotion': detected_emotion,
                'is_sarcasm': is_sarcasm,
                'stress_words': stress_words,
                'pauses': pauses,
                'complexity': complexity
            }
            
            st.success("✅ Analysis complete! Check the NLP Analysis tab for details.")
    
    if generate_button and input_text:
        with st.spinner("Generating speech..."):
            try:
                nlp_engine = st.session_state.nlp_engine
                tts_engine = st.session_state.tts_engine
                audio_processor = st.session_state.audio_processor
                
                preprocessed_text = nlp_engine.preprocess_text(input_text)
                
                selected_emotion = emotion_mode
                if auto_detect:
                    selected_emotion = nlp_engine.detect_emotion(preprocessed_text)
                    st.info(f"🎭 Auto-detected emotion: **{selected_emotion.upper()}**")
                
                valid, message = tts_engine.validate_text(preprocessed_text)
                if not valid:
                    st.error(f"❌ {message}")
                else:
                    estimated_duration = tts_engine.estimate_duration(preprocessed_text, speed_factor)
                    
                    tts_result = tts_engine.generate_speech(
                        preprocessed_text,
                        language=language,
                        emotion=selected_emotion,
                        speed=speed_factor,
                        pitch_shift=pitch_shift
                    )
                    
                    raw_audio_path = tts_result['audio_path']
                    emotion_speed = tts_result['final_speed']
                    emotion_pitch = tts_result['final_pitch']
                    
                    processed_audio = audio_processor.process_audio(
                        raw_audio_path,
                        pitch_shift=emotion_pitch,
                        speed_factor=emotion_speed,
                        clarity=clarity,
                        warmth=warmth,
                        environment=environment
                    )
                    
                    st.session_state.generated_audio = processed_audio
                    
                    audio_info = audio_processor.get_audio_info(processed_audio)
                    
                    st.success("✅ Speech generated successfully!")
                    
                    st.subheader("🔊 Generated Audio")
                    
                    col_audio1, col_audio2 = st.columns([3, 1])
                    
                    with col_audio1:
                        with open(processed_audio, 'rb') as audio_file:
                            audio_bytes = audio_file.read()
                            st.audio(audio_bytes, format='audio/wav')
                    
                    with col_audio2:
                        st.metric("Duration", f"{audio_info['duration']} sec")
                        st.metric("Sample Rate", f"{audio_info['sample_rate']} Hz")
                    
                    with open(processed_audio, 'rb') as audio_file:
                        st.download_button(
                            label="⬇️ Download Audio (WAV)",
                            data=audio_file.read(),
                            file_name=f"emotivoice_{selected_emotion}_{int(time.time())}.wav",
                            mime="audio/wav",
                            use_container_width=True
                        )
                    
                    st.info(f"**Emotion:** {selected_emotion.capitalize()} | **Environment:** {environment.capitalize()} | **Estimated Duration:** {estimated_duration:.1f}s")
                    
                    if os.path.exists(raw_audio_path):
                        os.unlink(raw_audio_path)
                    
            except Exception as e:
                st.error(f"❌ Error generating speech: {str(e)}")
    
    if not input_text and (analyze_button or generate_button):
        st.warning("⚠️ Please enter some text first!")

with tab2:
    st.subheader("📊 NLP Analysis Dashboard")
    
    if st.session_state.analysis_results:
        results = st.session_state.analysis_results
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            sentiment_score = results['sentiment']['compound']
            sentiment_label = "Positive" if sentiment_score > 0.05 else "Negative" if sentiment_score < -0.05 else "Neutral"
            st.metric("Sentiment", sentiment_label, f"{sentiment_score:.2f}")
        
        with col2:
            st.metric("Detected Emotion", results['detected_emotion'].upper())
        
        with col3:
            sarcasm_label = "YES" if results['is_sarcasm'] else "NO"
            st.metric("Sarcasm", sarcasm_label)
        
        with col4:
            st.metric("Complexity", results['complexity']['complexity'])
        
        st.markdown("---")
        
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.subheader("Sentiment Breakdown")
            sentiment_data = results['sentiment']
            
            st.write(f"**Polarity:** {sentiment_data['polarity']:.3f} (-1 = negative, +1 = positive)")
            st.progress((sentiment_data['polarity'] + 1) / 2)
            
            st.write(f"**Subjectivity:** {sentiment_data['subjectivity']:.3f} (0 = objective, 1 = subjective)")
            st.progress(sentiment_data['subjectivity'])
            
            st.markdown("**VADER Scores:**")
            st.write(f"- Positive: {sentiment_data['positive']:.3f}")
            st.write(f"- Neutral: {sentiment_data['neutral']:.3f}")
            st.write(f"- Negative: {sentiment_data['negative']:.3f}")
        
        with col_right:
            st.subheader("Text Complexity Analysis")
            complexity = results['complexity']
            
            st.metric("Word Count", complexity['word_count'])
            st.metric("Sentence Count", complexity['sentence_count'])
            st.metric("Avg Word Length", f"{complexity['avg_word_length']} chars")
            st.metric("Avg Sentence Length", f"{complexity['avg_sentence_length']} words")
        
        st.markdown("---")
        
        st.subheader("Stress Words Detection")
        stress_words = results['stress_words']
        
        if stress_words:
            stressed_text = " ".join([
                f"**{word}**" if is_stressed else word 
                for word, is_stressed in stress_words
            ])
            st.markdown(f"Words to emphasize are shown in **bold**: {stressed_text}")
        else:
            st.info("No stress words detected")
        
        st.markdown("---")
        
        st.subheader("Predicted Pauses")
        pauses = results['pauses']
        
        if pauses:
            pause_summary = f"**{len(pauses)} pauses detected:**"
            st.write(pause_summary)
            
            pause_types = {}
            for pause in pauses:
                pause_type = pause['type']
                pause_types[pause_type] = pause_types.get(pause_type, 0) + 1
            
            for pause_type, count in pause_types.items():
                st.write(f"- {pause_type.replace('_', ' ').title()}: {count}")
        else:
            st.info("No pauses detected")
        
    else:
        st.info("👆 Click 'Analyze Text' in the Text Input tab to see detailed NLP analysis")
        
        st.markdown("""
        ### Available NLP Features:
        
        - **Sentiment Analysis**: Detect positive, negative, or neutral sentiment
        - **Emotion Detection**: Identify emotions (calm, angry, excited, etc.)
        - **Sarcasm Detection**: Detect sarcastic tone in text
        - **Stress Word Prediction**: Identify words that should be emphasized
        - **Pause Prediction**: Determine optimal pause locations
        - **Text Complexity**: Analyze readability and complexity metrics
        """)

with tab3:
    st.subheader("About EmotiVoice Transformer")
    
    st.markdown("""
    **EmotiVoice Transformer** is a next-generation Text-to-Speech NLP system that combines 
    advanced natural language processing with emotional speech synthesis.
    
    ### 🎯 Core Capabilities
    
    - **Hyper-Realistic Speech**: Convert text to natural-sounding speech
    - **Emotion-Aware**: Detects and applies appropriate emotional tones
    - **Multi-Language**: Supports English, Hindi, and Hinglish
    - **Advanced NLP**: Sentiment analysis, sarcasm detection, stress prediction
    - **Audio Control**: Fine-tune pitch, speed, clarity, and warmth
    - **Acoustic Environments**: Simulate studio, phone, auditorium, or whisper settings
    
    ### 🎭 Available Emotions
    """)
    
    nlp = EmotiVoiceNLP()
    emotions = ['calm', 'formal', 'narrator', 'kid', 'angry', 'excited', 'whisper']
    
    for emotion in emotions:
        description = nlp.get_emotion_description(emotion)
        st.write(f"**{emotion.upper()}**: {description}")
    
    st.markdown("""
    ### 🎛️ Audio Parameters
    
    - **Pitch Shift**: Adjust voice pitch from -12 to +12 semitones
    - **Speed**: Control speaking rate from 0.5× to 2.0×
    - **Clarity**: Enhance or soften voice clarity
    - **Warmth**: Add bass warmth to the voice
    
    ### 🏛️ Acoustic Environments
    
    - **Studio**: Clean, professional sound
    - **Phone**: Optimized for phone call quality
    - **Auditorium**: Large room reverb
    - **Whisper**: Intimate, soft acoustic
    
    ### 🔬 NLP Analysis Features
    
    - Sentiment polarity and subjectivity scoring
    - VADER sentiment analysis
    - Automatic emotion detection
    - Sarcasm detection using linguistic patterns
    - Stress word identification for emphasis
    - Pause prediction at punctuation marks
    - Text complexity analysis
    
    ### 🚀 Usage Tips
    
    1. Enter or upload your text
    2. Enable auto-detect for automatic emotion selection
    3. Adjust audio parameters to your preference
    4. Analyze text to see detailed NLP insights
    5. Generate speech and download the audio file
    
    ### 📊 Technical Stack
    
    - **NLP**: NLTK, TextBlob, VADER Sentiment
    - **TTS**: Google Text-to-Speech (gTTS)
    - **Audio Processing**: Librosa, SciPy, SoundFile
    - **UI**: Streamlit
    """)
    
    st.markdown("---")
    st.markdown("**Built for educational and research purposes** | Advanced TTS NLP System")

st.sidebar.markdown("---")
st.sidebar.info("🎓 **EmotiVoice Transformer**\n\nAdvanced Text-to-Speech with NLP Intelligence")

if st.sidebar.button("🗑️ Clear Session", use_container_width=True):
    if st.session_state.generated_audio and os.path.exists(st.session_state.generated_audio):
        os.unlink(st.session_state.generated_audio)
    st.session_state.generated_audio = None
    st.session_state.analysis_results = None
    st.rerun()
