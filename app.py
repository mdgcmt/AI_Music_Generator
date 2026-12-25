import os
import re
import random
import tempfile
import wave
from collections import defaultdict, Counter
from functools import lru_cache

import numpy as np
import gradio as gr
from music21 import corpus, note, stream, instrument, meter, tempo, clef


# ------------------------------------------------------------
# 1. Dataset loading and Markov Chain training
# ------------------------------------------------------------

def load_bach_sequences(max_works=100):
    """Extract monophonic note sequences from the first Bach corpus works."""
    bach_files = corpus.getComposer("bach")
    selected_files = bach_files[:max_works]

    sequences = []
    processed_files = 0
    failed_files = 0

    for file_path in selected_files:
        try:
            score = corpus.parse(str(file_path))
            processed_files += 1

            for part in score.parts:
                sequence = []

                for element in part.flatten().notesAndRests:
                    if isinstance(element, note.Note):
                        sequence.append({
                            "pitch": int(element.pitch.midi),
                            "duration": float(element.duration.quarterLength)
                        })
                    else:
                        if len(sequence) >= 5:
                            sequences.append(sequence)
                        sequence = []

                if len(sequence) >= 5:
                    sequences.append(sequence)

        except Exception as exc:
            failed_files += 1
            print(f"Could not process {file_path}: {exc}")

    if not sequences:
        raise RuntimeError(
            "Không trích xuất được dữ liệu Bach. "
            "Hãy kiểm tra cài đặt music21 và dữ liệu corpus."
        )

    total_notes = sum(len(seq) for seq in sequences)
    print("===== DATASET SUMMARY =====")
    print(f"Works processed: {processed_files}")
    print(f"Failed works: {failed_files}")
    print(f"Melodic sequences: {len(sequences)}")
    print(f"Notes: {total_notes}")

    return sequences


class MarkovMusicModel:
    """Second-order Markov Chain: two previous pitches predict the next pitch."""

    def __init__(self):
        self.transitions = defaultdict(Counter)

    def train(self, sequences):
        for sequence in sequences:
            pitches = [item["pitch"] for item in sequence]
            for i in range(len(pitches) - 2):
                state = (pitches[i], pitches[i + 1])
                next_pitch = pitches[i + 2]
                self.transitions[state][next_pitch] += 1

    def predict(self, previous_notes):
        state = tuple(previous_notes[-2:])
        candidates = self.transitions.get(state)

        if not candidates:
            return None

        pitches = list(candidates.keys())
        weights = list(candidates.values())
        return random.choices(pitches, weights=weights, k=1)[0]


@lru_cache(maxsize=1)
def get_trained_model():
    """Load and train once per application process."""
    sequences = load_bach_sequences(max_works=100)
    model = MarkovMusicModel()
    model.train(sequences)
    print(f"Markov model trained with {len(model.transitions)} states.")
    return model, sequences


# ------------------------------------------------------------
# 2. Vietnamese prompt processing
# ------------------------------------------------------------

def process_prompt(prompt):
    text = prompt.lower()

    if any(word in text for word in ["buồn", "sad", "trầm", "u sầu"]):
        mood = "sad"
    elif any(word in text for word in ["vui", "happy", "tươi", "sôi động"]):
        mood = "happy"
    elif any(word in text for word in ["nhẹ nhàng", "thư giãn", "chill", "êm dịu"]):
        mood = "relaxing"
    elif any(word in text for word in ["hùng tráng", "epic", "mạnh mẽ"]):
        mood = "epic"
    else:
        mood = "neutral"

    if "violin" in text or "đàn vĩ cầm" in text:
        instrument_name = "Violin"
    elif "flute" in text or "sáo" in text:
        instrument_name = "Flute"
    elif "guitar" in text:
        instrument_name = "Guitar"
    else:
        instrument_name = "Piano"

    tempo_match = re.search(r"(\d{2,3})\s*(?:bpm)?", text)

    if tempo_match:
        bpm = max(50, min(180, int(tempo_match.group(1))))
    elif any(word in text for word in ["chậm", "slow"]):
        bpm = 70
    elif any(word in text for word in ["nhanh", "fast", "sôi động"]):
        bpm = 130
    else:
        bpm = 100

    return {
        "mood": mood,
        "instrument": instrument_name,
        "tempo": bpm
    }


# ------------------------------------------------------------
# 3. Melody generation
# ------------------------------------------------------------

def generate_melody(model, training_sequences, bars=8, bpm=100, mood="neutral"):
    scales = {
        "sad": [9, 11, 0, 2, 4, 5, 7],          # A minor
        "happy": [0, 2, 4, 5, 7, 9, 11],        # C major
        "relaxing": [5, 7, 9, 0, 2, 4, 5],      # F major
        "epic": [2, 4, 5, 7, 9, 10, 0],         # D minor
        "neutral": [0, 2, 4, 5, 7, 9, 11]       # C major
    }

    scale = scales.get(mood, scales["neutral"])
    min_pitch, max_pitch = 60, 84
    valid_pitches = [
        pitch for pitch in range(min_pitch, max_pitch + 1)
        if pitch % 12 in scale
    ]

    total_beats = bars * 4
    source = random.choice([seq for seq in training_sequences if len(seq) >= 2])

    first_two = [
        item["pitch"] for item in source
        if item["pitch"] in valid_pitches
    ]
    previous_notes = first_two[:2] if len(first_two) >= 2 else [69, 72]

    duration_pool = [
        item["duration"]
        for seq in training_sequences
        for item in seq
        if 0 < item["duration"] <= 2
    ]
    if not duration_pool:
        duration_pool = [0.5, 1.0]

    melody = []
    current_time = 0.0

    while current_time < total_beats - 1e-9:
        state = tuple(previous_notes[-2:])
        candidates = model.transitions.get(state, Counter())

        valid_candidates = {
            pitch: count for pitch, count in candidates.items()
            if pitch in valid_pitches
        }

        if valid_candidates:
            pitches = list(valid_candidates.keys())
            weights = list(valid_candidates.values())

            for i, pitch in enumerate(pitches):
                interval = pitch - previous_notes[-1]
                distance = abs(interval)

                if mood == "sad":
                    factor = 1.5 if interval < 0 else 1.0
                    if distance <= 2:
                        factor *= 1.3
                elif mood == "happy":
                    factor = 1.4 if interval > 0 else 1.0
                elif mood == "relaxing":
                    factor = 1.8 if distance <= 2 else 0.6
                elif mood == "epic":
                    factor = 1.8 if distance >= 4 else 0.8
                else:
                    factor = 1.0

                weights[i] *= factor

            next_pitch = random.choices(pitches, weights=weights, k=1)[0]
        else:
            nearest = sorted(
                valid_pitches,
                key=lambda pitch: abs(pitch - previous_notes[-1])
            )
            next_pitch = random.choice(nearest[:3])

        position_in_bar = current_time % 4
        remaining_in_bar = 4 - position_in_bar

        if mood in ["sad", "relaxing"]:
            preferred = [d for d in duration_pool if d >= 0.5]
        elif mood == "happy":
            preferred = [d for d in duration_pool if d <= 1.0]
        else:
            preferred = duration_pool

        if not preferred:
            preferred = [0.5, 1.0]

        valid_durations = [d for d in preferred if d <= remaining_in_bar + 1e-9]
        if not valid_durations:
            valid_durations = [remaining_in_bar]

        duration = min(random.choice(valid_durations), total_beats - current_time)

        melody.append({
            "pitch": next_pitch,
            "duration": duration,
            "start": current_time
        })

        previous_notes.append(next_pitch)
        previous_notes = previous_notes[-2:]
        current_time += duration

    return melody


# ------------------------------------------------------------
# 4. WAV audio synthesis
# ------------------------------------------------------------

def export_audio(melody, bpm, output_path):
    sample_rate = 22050
    audio_parts = []

    for item in melody:
        frequency = 440 * (2 ** ((item["pitch"] - 69) / 12))
        duration_seconds = item["duration"] * 60 / bpm
        sample_count = max(1, int(sample_rate * duration_seconds))

        t = np.linspace(
            0, duration_seconds, sample_count, endpoint=False
        )

        sound = (
            np.sin(2 * np.pi * frequency * t)
            + 0.25 * np.sin(2 * np.pi * frequency * 2 * t)
            + 0.10 * np.sin(2 * np.pi * frequency * 3 * t)
        )

        fade_length = min(int(sample_rate * 0.03), len(sound) // 2)
        if fade_length > 0:
            envelope = np.ones(len(sound))
            envelope[:fade_length] = np.linspace(0, 1, fade_length)
            envelope[-fade_length:] = np.linspace(1, 0, fade_length)
            sound *= envelope

        audio_parts.append(sound)

    audio = np.concatenate(audio_parts)
    audio = audio / (np.max(np.abs(audio)) + 1e-8)
    audio_int16 = (audio * 32767).astype(np.int16)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with wave.open(output_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_int16.tobytes())

    return output_path


# ------------------------------------------------------------
# 5. Application callback
# ------------------------------------------------------------

def generate_for_ui(prompt):
    try:
        if not prompt or not prompt.strip():
            raise ValueError("Vui lòng nhập mô tả âm nhạc!")

        config = process_prompt(prompt)
        model, training_sequences = get_trained_model()

        melody = generate_melody(
            model,
            training_sequences,
            bars=8,
            bpm=config["tempo"],
            mood=config["mood"]
        )

        score = stream.Score()
        part = stream.Part()

        instruments = {
            "Piano": instrument.Piano,
            "Violin": instrument.Violin,
            "Flute": instrument.Flute,
            "Guitar": instrument.AcousticGuitar
        }

        part.insert(0, instruments[config["instrument"]]())
        part.insert(0, meter.TimeSignature("4/4"))
        part.insert(0, tempo.MetronomeMark(number=config["tempo"]))
        part.insert(0, clef.TrebleClef())

        for item in melody:
            music_note = note.Note(item["pitch"])
            music_note.duration.quarterLength = item["duration"]
            part.insert(item["start"], music_note)

        score.append(part)

        # A separate folder per request avoids file collisions.
        output_dir = tempfile.mkdtemp(prefix="ai_music_")
        midi_path = os.path.join(output_dir, "ai_generated.mid")
        xml_path = os.path.join(output_dir, "ai_generated.musicxml")
        audio_path = os.path.join(output_dir, "ai_generated.wav")

        score.write("midi", fp=midi_path)
        score.write("musicxml", fp=xml_path)
        export_audio(melody, config["tempo"], audio_path)

        mood_vn = {
            "sad": "Buồn",
            "happy": "Vui tươi",
            "relaxing": "Thư giãn",
            "epic": "Hùng tráng",
            "neutral": "Trung tính"
        }

        summary = f"""
## 🎉 Tạo nhạc thành công!

| Thông tin | Kết quả |
|---|---|
| 🎭 Cảm xúc | **{mood_vn.get(config['mood'], 'Trung tính')}** |
| 🎹 Nhạc cụ | **{config['instrument']}** |
| ⏱️ Tốc độ | **{config['tempo']} BPM** |
| 🎼 Nhịp | **4/4** |
| 📏 Độ dài | **8 ô nhịp (32 phách)** |
| 🎵 Số nốt | **{len(melody)} nốt** |

### 📁 File đã sẵn sàng
- Audio WAV: Nghe trực tiếp bên dưới.
- MIDI: Tải về để sử dụng trong phần mềm âm nhạc.
- MusicXML: Tải về để xem bản nhạc trên MuseScore.

*Thuật toán sinh nhạc: Second-order Markov Chain.*
*Audio WAV sử dụng phương pháp tổng hợp sóng đơn giản.*
"""
        return summary, audio_path, midi_path, xml_path

    except Exception as exc:
        return f"**Không thể tạo nhạc:** {str(exc)}", None, None, None


# ------------------------------------------------------------
# 6. Gradio interface
# ------------------------------------------------------------

with gr.Blocks(title="AI Music Generator") as demo:
    gr.Markdown("""
    # 🎵 AI MUSIC GENERATOR

    ### Tạo giai điệu từ mô tả văn bản tiếng Việt

    Nhập mô tả về cảm xúc, nhạc cụ và tốc độ.
    Ứng dụng tạo giai điệu 8 ô nhịp và xuất Audio, MIDI, MusicXML.
    """)

    prompt_input = gr.Textbox(
        label="Mô tả âm nhạc",
        placeholder="Ví dụ: Tạo một giai điệu piano buồn, chậm, 75 BPM",
        lines=3
    )

    with gr.Row():
        generate_button = gr.Button("🎵 Tạo nhạc", variant="primary")
        clear_button = gr.Button("🔄 Làm mới", variant="secondary")

    result_output = gr.Markdown(label="Thông tin giai điệu")
    audio_output = gr.Audio(label="🎵 Nghe thử giai điệu", type="filepath")

    with gr.Row():
        midi_output = gr.File(label="📄 Tải MIDI")
        xml_output = gr.File(label="📄 Tải MusicXML")

    generate_button.click(
        fn=generate_for_ui,
        inputs=prompt_input,
        outputs=[result_output, audio_output, midi_output, xml_output]
    )

    clear_button.click(
        fn=lambda: ("", "", None, None, None),
        inputs=None,
        outputs=[
            prompt_input,
            result_output,
            audio_output,
            midi_output,
            xml_output
        ]
    )


if __name__ == "__main__":
    demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 10000)),
    theme=gr.themes.Soft()
)
