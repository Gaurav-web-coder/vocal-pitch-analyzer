import librosa
import numpy as np
import warnings
import os

# Suppress librosa warnings for a cleaner terminal output
warnings.filterwarnings('ignore')

def analyze_vocal_track(file_path):
    """Extracts tempo, key, and pitch variance from a vocal audio file."""
    # 1. Load the audio file
    y, sr = librosa.load(file_path)
    
    # 2. Estimate the Tempo (BPM)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    
    # 3. Estimate Pitch using pYIN (restricted to human vocal range C2-C7)
    f0, _, _ = librosa.pyin(
        y, 
        fmin=librosa.note_to_hz('C2'), 
        fmax=librosa.note_to_hz('C7'), 
        sr=sr
    )
    
    # 4. Estimate Key using a Chromagram
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    key_index = np.argmax(np.sum(chroma, axis=1))
    notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    estimated_key = notes[key_index]
    
    # Calculate how much the pitch wavers
    valid_pitches = f0[~np.isnan(f0)]
    pitch_variance = np.std(valid_pitches) if len(valid_pitches) > 0 else 0
    
    return tempo, estimated_key, pitch_variance

def solution_advisor(tempo, estimated_key, pitch_variance):
    """Provides production advice based on the extracted audio data."""
    print("\n" + "="*40)
    print("        TRACK ANALYSIS RESULTS")
    print("="*40)
    
    # Handle tempo formatting
    bpm = tempo[0] if isinstance(tempo, np.ndarray) else tempo
    print(f"Detected Key:   {estimated_key}")
    print(f"Estimated BPM:  {bpm:.2f}")
    
    print("\n" + "="*40)
    print("        PRODUCTION ADVISOR")
    print("="*40)
    
    # Pitch Correction Advice
    print("\n[ Pitch Correction Plugin Settings ]")
    if pitch_variance > 50:
        print("Vocals show high pitch variance.")
        print("Recommendation: Set your pitch correction plugin's retune speed to 0 (fastest).")
        print("Effect: Locks the pitch tight and creates a sharp, robotic/metallic vocal texture.")
    else:
        print("Vocals are relatively stable.")
        print("Recommendation: Use a slower retune speed (around 40-60).")
        print("Effect: Maintains a natural, human feel while gently pulling notes onto the grid.")
        
    # Stylistic Advice
    print("\n[ Stylistic Direction ]")
    if bpm > 130:
        print("High BPM detected.")
        print("Vibe Match: 'Arrogance' Theme")
        print("Production: Perfectly suited for aggressive, street-style tracks. Layer heavy 808s, fast hi-hat rolls, and sharp vocal chops.")
    elif bpm < 100:
        print("Slower BPM detected.")
        print("Vibe Match: 'L.U.V' (Lost Until Vanish) Theme")
        print("Production: Fits a vintage, romantic aesthetic. Wash the vocals in reverb, utilize delays, and pair with melodic acoustic elements.")
    else:
        print("Mid-tempo detected.")
        print("Vibe Match: Standard Pop / Commercial")
        print("Production: Ensure the vocal sits clearly above the main synths with moderate compression.")
    print("="*40 + "\n")

if __name__ == "__main__":
    print("\n🎤 Vocal Pitch & BPM Analyzer 🎤")
    file_path = input("Enter the exact name/path of your raw vocal .wav file: ").strip()
    
    # Strip quotes if the user drags and drops the file into the terminal
    file_path = file_path.strip('"').strip("'")
    
    if os.path.exists(file_path):
        print("\nAnalyzing audio... (This may take a moment depending on the file length)")
        tempo, key, variance = analyze_vocal_track(file_path)
        solution_advisor(tempo, key, variance)
    else:
        print("\n❌ Error: File not found. Please make sure the file is in the same folder as this script, or provide the full file path.")