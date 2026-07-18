import streamlit as st
import librosa
import numpy as np
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="Vocal Analyzer & Solution Advisor",
    page_icon="🎤",
    layout="centered"
)

# --- Audio Processing Functions ---
def analyze_vocal_track(uploaded_file):
    # Load 30 seconds of audio at 22050Hz
    y, sr = librosa.load(uploaded_file, sr=22050, duration=30.0)
    
    # 1. Estimate Tempo
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    raw_bpm = tempo[0] if isinstance(tempo, np.ndarray) else tempo
    bpm = round(raw_bpm)
    
    # 2. Separate harmonics from percussives
    y_harmonic, _ = librosa.effects.hpss(y)
    
    # 3. ⚡ ULTIMATE UPGRADE: Krumhansl-Schmuckler Key Detection
    chroma = librosa.feature.chroma_cqt(y=y_harmonic, sr=sr)
    chroma_vals = np.sum(chroma, axis=1)
    
    # Standard cognitive profiles for Major and Minor scales
    maj_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    best_corr = -1.0
    estimated_key = ""
    
    # Loop through all 12 keys and find the mathematical best fit
    for i in range(12):
        # Rotate the profiles to match the current root note being tested
        maj_shift = np.roll(maj_profile, i)
        min_shift = np.roll(min_profile, i)
        
        # Calculate how well our audio matches the shifted scale profile
        maj_corr = np.corrcoef(chroma_vals, maj_shift)[0, 1]
        min_corr = np.corrcoef(chroma_vals, min_shift)[0, 1]
        
        if maj_corr > best_corr:
            best_corr = maj_corr
            estimated_key = f"{notes[i]} Major"
            
        if min_corr > best_corr:
            best_corr = min_corr
            estimated_key = f"{notes[i]} Minor"
    
    # 4. Estimate Pitch Variance
    f0, _, _ = librosa.pyin(
        y, 
        fmin=librosa.note_to_hz('C2'), 
        fmax=librosa.note_to_hz('C7'), 
        sr=sr
    )
    valid_pitches = f0[~np.isnan(f0)]
    pitch_variance = np.std(valid_pitches) if len(valid_pitches) > 0 else 0
    
    return bpm, estimated_key, pitch_variance

# --- Web UI ---
st.title("🎤 Vocal Pitch, BPM & Key Finder")
st.subheader("Upload your raw vocal track to receive instant production advice.")

st.markdown("---")

# File Uploader UI Widget
uploaded_file = st.file_uploader(
    "Choose a vocal audio file...", 
    type=["wav", "mp3", "ogg", "m4a"]
)

if uploaded_file is not None:
    # Playable audio widget so the user can hear what they uploaded
    st.audio(uploaded_file, format='audio/wav')
    
    # Status spinner while processing the audio algorithms
    with st.spinner("Analyzing audio frequencies and transients... Please wait."):
        try:
            bpm, key, pitch_variance = analyze_vocal_track(uploaded_file)
            
            # --- Displaying Metrics ---
            st.success("Analysis Complete!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Detected Key", value=key)
            with col2:
                st.metric(label="Estimated BPM", value=f"{bpm:.1f}")
            
            st.markdown("---")
            st.subheader("💡 Production Advisor Solutions")
            
            # --- Advisor Logic UI Blocks ---
            # 1. Pitch Correction Plugin Configuration
            st.markdown("### 🎛️ Pitch Correction Settings")
            if pitch_variance > 50:
                st.warning("**Observation:** Vocals show high pitch variance.")
                st.info("**Recommendation:** Set your pitch correction plugin's retune speed to **0 (fastest)**.")
                st.write("👉 *Effect:* Locks the pitch tight and creates a sharp, robotic/metallic vocal texture ideal for modern trap or pop.")
            else:
                st.success("**Observation:** Vocals are relatively stable.")
                st.info("**Recommendation:** Use a slower retune speed (**around 40-60**).")
                st.write("👉 *Effect:* Maintains a natural, human feel while gently pulling drifting notes perfectly onto the grid.")
                
            # 2. Aesthetic & Production Direction
            st.markdown("### 🎵 Stylistic Direction")
            if bpm > 130:
                st.error("⚡ **Vibe Match: 'Arrogance' Aesthetic**")
                st.write("Perfectly suited for aggressive, street-style production. We recommend layering heavy, aggressive 808 basslines, rapid-fire hi-hat drill rolls, and hard vocal chops.")
            elif bpm < 100:
                st.info("🌊 **Vibe Match: 'L.U.V' (Lost Until Vanish) Aesthetic**")
                st.write("Fits a vintage, romantic, and atmospheric soundscape. We recommend washing the vocals heavily in deep plate reverb, long stereo delays, and pairing them with clean melodic acoustic instruments.")
            else:
                st.success("🎹 **Vibe Match: Commercial Pop / Mid-Tempo Pop**")
                st.write("Great for standard pop arrangement. Focus heavily on clean vocal compression to ensure the performance cuts right over the top of the main synths.")

        except Exception as e:
            st.error(f"An error occurred while processing the audio file: {e}")
            st.info("Tip: Try uploading an uncompressed `.wav` file for best processing stability.")