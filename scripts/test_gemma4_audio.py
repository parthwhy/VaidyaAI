import ollama, base64, subprocess, tempfile, os, sys

# Fix Windows terminal UnicodeEncodeError for Hindi characters
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

def prep_audio(path):
    tmp = tempfile.mktemp(suffix='.wav')
    subprocess.run(['ffmpeg', '-i', path, '-ar', '16000', 
                    '-ac', '1', tmp, '-y'], capture_output=True)
    with open(tmp, 'rb') as f:
        data = f.read()
    os.unlink(tmp)
    return base64.b64encode(data).decode()

audio_path = "vaidya_backend/audio.mp3"
print(f"Loading and converting {audio_path} using FFmpeg...")
audio_b64 = prep_audio(audio_path)

print("Audio converted. Sending to Ollama (gemma4:e2b)...")

try:
    response = ollama.chat(
        model="gemma4:e2b",
        messages=[{
            "role": "user",
            "content": "यह एक भारतीय डॉक्टर और मरीज़ की बातचीत है। सुनकर exact transcription दें। एक बार लिखें, repeat मत करें।",
            "images": [audio_b64],
        }],
        options={
            "num_ctx": 8000,
            "repeat_penalty": 1.3,   # stops loops
            "temperature": 0.1,       # deterministic
            "stop": ["ठीक है?", "।।"] # hard stop if it loops
        }
    )
    print("\n--- Gemma4 E2B Response ---")
    print(response['message']['content'])
except Exception as e:
    print(f"\nOllama crashed or failed: {e}")

