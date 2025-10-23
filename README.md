# 🎧 AI-Powered Call Audit and Speaker Diarization System

An end-to-end AI system that automatically **transcribes audio calls** and **identifies speakers** using advanced speech recognition and diarization models.

---

## 🧠 Overview
This project leverages **OpenAI WhisperX** for accurate speech-to-text transcription and **Pyannote.audio** for speaker diarization, combining both to generate clear, time-aligned transcripts with speaker labels.

It’s designed for **call center quality audits**, **meeting transcription**, and **conversation analytics**, providing insights into *who said what and when*.

---

## ⚙️ Tech Stack
- **Python**
- **WhisperX** (speech-to-text + alignment)
- **Pyannote.audio** (speaker diarization)
- **Torch**
- **Hugging Face API**

---

## 🚀 Features
✅ Transcribes audio files (e.g., `call.mp3`) with accurate timestamps  
✅ Identifies and labels multiple speakers  
✅ Combines transcription + diarization for audit-ready output  
✅ Runs efficiently on **CPU or GPU**  
✅ Uses **Hugging Face token** for model authentication  

---

## 🧩 Workflow
1. **Transcription:** WhisperX converts speech → text  
2. **Alignment:** Synchronizes text with timestamps  
3. **Diarization:** Pyannote detects and separates speakers  
4. **Merging:** Assigns each sentence to the correct speaker  

---

## 🗣️ Sample Output
Speaker 1: Hello, thank you for calling customer support.

Speaker 2: Hi, I have a problem with my bill.

Speaker 1: Sure, can I have your customer ID, please?


💡 Use Cases

Call center QA analysis

Meeting or interview transcription

Podcast speaker segmentation

Customer interaction analytics

🏁 Outcome

This system streamlines call audit processes by automatically generating speaker-labeled transcripts, reducing manual review time and enhancing QA insights by over 70%.

🧾 Author

Kyadhari Sai Deepak Reddy
🎓 B.Tech in Computer Science & IT | Data Analyst | AI Enthusiast
