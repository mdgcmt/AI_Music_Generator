# AI Music Generator

A Vietnamese text-based music generation application. Users describe a desired mood, instrument, and tempo in Vietnamese; the application generates an eight-bar monophonic melody and exports WAV, MIDI, and MusicXML files.

## Features

- Vietnamese keyword-based prompt processing.
- Mood categories: sad, happy, relaxing, epic, and neutral.
- Instrument selection: piano, violin, flute, and guitar.
- Tempo parsing with a supported range of 50–180 BPM.
- Melody generation using a second-order Markov Chain.
- Mood-conditioned pitch selection and scale constraints.
- Eight bars in 4/4 time.
- WAV audio preview, MIDI export, and MusicXML export.
- Gradio web interface with a clear/reset button.

## How it works

1. The application extracts note sequences from up to 100 works in the Bach corpus provided by `music21`.
2. A second-order Markov Chain learns pitch transitions. A state consists of the two previous pitches; transition frequencies are used as sampling weights for the next pitch.
3. A keyword-based Vietnamese prompt processor identifies mood, instrument, and tempo.
4. The melody generator applies predefined pitch scales, a C4–C6 pitch range, mood-related heuristic weights, and bar-duration constraints.
5. The application exports WAV, MIDI, and MusicXML files.

## Important limitations

- This is a statistical Markov Chain generator, not a deep-learning or large language model.
- Prompt understanding is keyword-based; it does not perform general semantic language understanding.
- Mood conditioning uses predefined scales and heuristic probability weights. It is not learned from emotion-labelled music.
- The training source is limited to Bach works available in the `music21` corpus.
- The generated melody is monophonic.
- WAV playback uses simple synthesized harmonics. It does not reproduce realistic piano, violin, flute, or guitar samples. Instrument selection is represented in the MIDI/MusicXML score.
- Musical quality and emotional perception have not been established by a formal listener study.

## Requirements

- Python 3.10 or newer is recommended.
- Dependencies are listed in `requirements.txt`.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/mdgcmt/AI_Music_Generator.git
cd AI_Music_Generator
```

### 2. Create and activate a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
python app.py
```

Open the local URL printed by Gradio in the terminal (usually `http://127.0.0.1:7860`).

The first launch may take longer because the application extracts the Bach corpus and trains the Markov Chain. The trained model is cached for the lifetime of the application process.

## Example prompts

- `Tạo một giai điệu piano buồn và chậm, tempo 75 BPM`
- `Tạo một bản nhạc vui tươi bằng violin, tempo 120 BPM`
- `Tạo giai điệu sáo nhẹ nhàng, thư giãn`
- `Tạo một giai điệu guitar hùng tráng, tempo 130 BPM`

## Output files

- **WAV**: listen to the generated melody in the application.
- **MIDI**: use in a Digital Audio Workstation or notation software.
- **MusicXML**: open and edit the score in notation software such as MuseScore.

## Repository structure

```text
AI_Music_Generator/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset and attribution

The application uses the Bach corpus distributed with the `music21` Python package. The program processes up to the first 100 corpus entries returned by `music21.corpus.getComposer("bach")` at startup. The dataset files are not copied into this repository.

Please consult the `music21` documentation and the source corpus information for details about individual works and their usage terms.

## Project description

AI Music Generator is an educational prototype demonstrating a lightweight pipeline for text-conditioned melody generation. It combines rule-based prompt processing with a second-order Markov Chain and music-theory constraints to generate short melodies from textual descriptions.
