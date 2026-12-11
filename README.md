# Mistri - Indian-Language Machine Repair Assistant

Mistri is a conversational repair assistant for supported machines. It uses Sarvam AI for machine identification, troubleshooting, spoken responses, and (in the web app) audio transcription. Repair procedures and safety information are loaded from the local JSON knowledge base.

## Features

- Hindi-first repair conversations, with language and register options in the web interface.
- Text and microphone/audio input in the web interface.
- Step-by-step guidance, safety warnings, and a handover note when a repair should be escalated.
- Local machine catalog, glossary, and repair manuals in `data/`.
- A command-line interface as an alternative to the web app.

The bundled knowledge base currently contains a Kirloskar 1 HP water-pump manual. Do not assume a machine or procedure is supported unless it is in the local catalog and manuals.

## Requirements

- Python 3
- A Sarvam AI API subscription key
- Internet access for Sarvam AI API requests

## Setup

Open PowerShell in the project folder and install the Python packages:

```powershell
cd C:\Users\asmit\sarvam
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root with your API key:

```text
SARVAM_API_KEY=your_sarvam_api_key
```

Replace the placeholder with your key. `.env` is excluded by `.gitignore`; do not commit or share it.

## Run

Launch the web interface:

```powershell
python app.py
```

The app listens on `0.0.0.0` and uses the `PORT` environment variable when provided (default: `7860`).
Open the local URL printed in the terminal when running locally.

## Deploy

Configure `SARVAM_API_KEY` in your hosting provider's environment variables or secrets settings.
Do not commit the key: `.env` is excluded by `.gitignore`. Install dependencies from
`requirements.txt`; the app binds to `0.0.0.0` and reads the platform-assigned `PORT`.

Each browser session has its own assistant and conversation state. The API key is shared
through the server environment, so configure it only in the host's secret settings.

To use the command-line interface instead:

```powershell
python cli.py
```

Type `exit` to leave the CLI. During a repair, you can ask for the next step, a slower explanation, or a different explanation.

`main.py` is a minimal Sarvam chat API connectivity check. It sends a short greeting request:

```powershell
python main.py
```

`test_mistri.py` runs a multi-turn integration flow and makes live Sarvam API calls; it may use API quota:

```powershell
python test_mistri.py
```

## Project layout

```text
app.py                 Gradio web interface
cli.py                 Command-line interface
main.py                Minimal Sarvam API check
test_mistri.py         Live multi-turn integration test
mistri/                Assistant, prompts, knowledge base, and voice integration
data/                  Machine catalog, glossary, and repair manuals
static/audio/          Generated speech audio
```

## Push this folder to GitHub

From PowerShell in the project folder:

```powershell
cd C:\Users\asmit\sarvam
git init
git branch -M main
git add .
git status
```

Before committing, confirm that `.env` is **not** listed as staged. Then commit and configure the GitHub remote:

```powershell
git commit -m "Add Mistri repair assistant"
git remote add origin https://github.com/Asmitha-6364/sarvam.git
git push -u origin main
```

If `origin` is already configured, update it instead of adding it again:

```powershell
git remote set-url origin https://github.com/Asmitha-6364/sarvam.git
git push -u origin main
```

If Git reports that your author identity is not configured, set it and retry the commit:

```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

If the push is rejected because the GitHub repository already contains commits, fetch and reconcile the remote history before pushing. Do not force-push unless you explicitly intend to replace the remote history.
