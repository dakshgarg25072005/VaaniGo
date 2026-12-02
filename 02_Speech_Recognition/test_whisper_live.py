import torch
import sounddevice as sd
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Change your model path here
MODEL_PATH = r"C:\whisper_test\whisper_noisy_v3\best_model"

SAMPLE_RATE = 16000
DURATION = 5  # Recording duration in seconds

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
processor = WhisperProcessor.from_pretrained(MODEL_PATH)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH)
model = model.to(device)
model.eval()

print("Model loaded successfully")
print("Device:", device)

while True:
    try:
        input("\nPress Enter to start recording...")
        print("Speak now...")

        audio = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()
        print("Processing...")

        features = processor(
            audio.flatten(),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        ).input_features.to(device)

        with torch.inference_mode():
            predicted_ids = model.generate(
                features,
                language="punjabi",
                task="transcribe",
                num_beams=5
            )

        text = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        print("Transcription:", text)

    except KeyboardInterrupt:
        print("\nStopped")
        break