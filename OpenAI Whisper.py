import torch
import warnings
from pyannote.audio import Pipeline
from whisperx.diarize import DiarizationPipeline
import whisperx
import os
import time

# --- CONFIGURATION ---
warnings.filterwarnings("ignore", category=UserWarning)
device = "cpu"
audio_file = "call.mp3"

# --- 1. Set HF Token (This is how the script retrieves the key from PyCharm) ---
HF_TOKEN = os.environ.get("HUGGINGFACE_TOKEN")

# --- 1/3: Running Transcription & Alignment (WHISPERX STAGE) ---
print("--- 1/3: Running Transcription & Alignment (WHISPERX) ---")

try:
    audio = whisperx.load_audio(audio_file)

    model = whisperx.load_model("base", device=device, compute_type="float32")
    result = model.transcribe(audio, batch_size=16, language='en')

    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    del model  # Free up memory
    torch.cuda.empty_cache()  # Clear cache

    # --- 2/3: SPEAKER DIARIZATION (PYANNTOE STAGE) ---
    print("\n--- 2/3: Running Speaker Diarization (PYANNTOE) ---")

    # Load Pyannote Diarization Pipeline (Authentication is handled by the token)
    # The pipeline will now use the token you passed via the variable
    diarize_pipeline = DiarizationPipeline(
        model_name="pyannote/speaker-diarization@2.1",
        device=device,
        use_auth_token=HF_TOKEN
    )

    # Run the diarization
    diarization_result = diarize_pipeline(audio_file)

    # --- 3/3: ASSIGN SPEAKERS & FINAL OUTPUT ---
    print("\n--- 3/3: Assigning Speakers to Transcript ---")

    final_result = whisperx.assign_word_speakers(diarization_result, result)

    # --- FINAL CLEAN OUTPUT ---    
    print("\n--- FINAL QA AUDIT SEGMENTATION ---")

    for segment in final_result["segments"]:
        speaker_label = f"Speaker {segment.get('speaker', 'N/A')}:"
        print(f"{speaker_label: <15} {segment['text'].strip()}")

    print("\nProcess complete.")

except Exception as e:
    print(f"\n--- CRITICAL PROCESS FAILURE ---")
    print(f"Error: {e}")
    print("ACTION REQUIRED: Check Hugging Face token in Run Configurations for the HUGGINGFACE_TOKEN variable.")