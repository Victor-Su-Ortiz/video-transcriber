"""
transcribe_space.py
-------------------
Download the audio from an X (Twitter) Space and transcribe it to text WITH speaker
labels — 100% locally and for free.

What it does:
  1. Uses yt-dlp to download the Space's audio and convert it to an MP3 file.
  2. Uses pyannote.audio to figure out WHO is speaking and when (speaker diarization).
  3. Uses openai-whisper (the "base" model) to transcribe WHAT was said.
  4. Merges the two, then saves a clean, paragraph-grouped, speaker-labeled
     'transcript.txt'.

Everything runs on your own computer. pyannote needs a free Hugging Face token the
first time (see the setup instructions). After the models download once, it works offline.

Usage:
  # Recommended: put your Hugging Face token in an environment variable first.
  export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxx"
  python transcribe_space.py "https://x.com/i/spaces/XXXXXXXXXXXXX"

  # Or just run it and you'll be prompted for the URL (and token, if not set):
  python transcribe_space.py
"""

import os
import sys
import subprocess

# Third-party libraries installed via pip (see the setup instructions below).
import yt_dlp
import whisper


# The MP3 we download to, the WAV we analyze, and the final text file we write.
AUDIO_FILENAME = "space_audio.mp3"
WAV_FILENAME = "space_audio.wav"
TRANSCRIPT_FILENAME = "transcript.txt"

# The pyannote model that does speaker diarization. This exact name must be
# "agreed to" on the Hugging Face website with your account (see setup steps).
# community-1 is the model pyannote.audio 4.x is built around.
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


def download_audio(space_url):
    """Download the audio from an X Space URL and save it as an MP3 file."""
    print("=" * 60)
    print("STEP 1 of 4: Downloading audio from the X Space...")
    print("=" * 60)

    # If we already downloaded this audio, reuse it instead of downloading again.
    if os.path.exists(AUDIO_FILENAME):
        print(f"\nFound existing '{AUDIO_FILENAME}' — skipping download and reusing it.")
        print("(Delete that file if you want to re-download from scratch.)\n")
        return

    # yt-dlp options:
    #   - 'format': grab the best available audio-only stream.
    #   - 'outtmpl': the output file name WITHOUT extension (yt-dlp adds it).
    #   - 'postprocessors': use FFmpeg to convert the downloaded audio to MP3.
    ydl_options = {
        "format": "bestaudio/best",
        "outtmpl": "space_audio",  # becomes "space_audio.mp3" after conversion
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        # Show yt-dlp's own progress bar in the console.
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(ydl_options) as ydl:
        ydl.download([space_url])

    if not os.path.exists(AUDIO_FILENAME):
        print("\nERROR: The audio file was not created.")
        print("Double-check that the X Space URL is correct and the Space has ended")
        print("(live Spaces usually can't be downloaded).")
        sys.exit(1)

    print(f"\nDownload complete! Saved audio as '{AUDIO_FILENAME}'.\n")


def convert_to_wav():
    """Re-encode the downloaded audio to a clean 16kHz mono WAV.

    Why: pyannote.audio is strict about exact sample counts and can crash on MP3
    files whose frame boundaries don't line up perfectly ('resulted in N samples
    instead of the expected M samples'). A freshly re-encoded WAV avoids this, and
    Whisper reads WAV files just fine too. 16kHz mono is what both tools expect.
    """
    print("Preparing audio (converting to a clean 16kHz mono WAV)...")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", AUDIO_FILENAME,
            "-ar", "16000",   # 16 kHz sample rate
            "-ac", "1",       # mono
            WAV_FILENAME,
        ],
        check=True,
        capture_output=True,  # keep ffmpeg's noisy logs out of our clean output
    )
    print(f"Audio ready: '{WAV_FILENAME}'.\n")


def load_dotenv(path=".env"):
    """Load simple KEY=VALUE lines from a .env file into environment variables.

    Tiny built-in parser so we don't need the python-dotenv package. Lines that
    are blank or start with '#' are ignored. Existing env vars are NOT overwritten.
    """
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            # Strip surrounding quotes if the user wrapped the value in them.
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def get_hf_token():
    """Get the Hugging Face access token from an env var, or ask the user for it."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("\nSpeaker identification (pyannote) needs a free Hugging Face token.")
        print("See the setup instructions if you don't have one yet.")
        token = input("Paste your Hugging Face token (starts with 'hf_'):\n> ").strip()
    if not token:
        print("\nNo token provided, so speakers can't be identified. Exiting.")
        sys.exit(1)
    return token


def diarize_audio(hf_token):
    """Figure out WHO speaks WHEN. Returns a list of (start, end, speaker) tuples."""
    print("=" * 60)
    print("STEP 2 of 4: Identifying speakers (diarization)...")
    print("(The first run downloads the pyannote model. Please wait.)")
    print("=" * 60)

    # Import here so users who only want plain transcription aren't forced to
    # install pyannote, and so we can show a friendly message if it's missing.
    try:
        from pyannote.audio import Pipeline
    except ImportError:
        print("\nERROR: pyannote.audio is not installed.")
        print("Install it with:  pip install pyannote.audio")
        sys.exit(1)

    # Load the pretrained diarization pipeline using your Hugging Face token.
    # (pyannote.audio 4.x uses 'token='; older 3.x used 'use_auth_token='.)
    try:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=hf_token)
    except Exception as error:
        # The most common failure is a gated-repo 403: token is valid but you
        # haven't clicked "Agree and access" on the model page yet.
        print("\nERROR: Could not load the pyannote model.")
        print("This almost always means you haven't accepted the model's terms yet,")
        print("OR your token doesn't have read access to gated repos.")
        print("\nFix it, then run the script again:")
        print(f"  Visit https://hf.co/{DIARIZATION_MODEL} and click 'Agree and access'.")
        print(f"\nOriginal error: {error}")
        sys.exit(1)

    if pipeline is None:
        # from_pretrained returns None when access to the model wasn't granted.
        print("\nERROR: Could not load the pyannote model.")
        print("This almost always means you haven't accepted the model's terms yet.")
        print(f"Visit https://hf.co/{DIARIZATION_MODEL} , click 'Agree and access',")
        print("and make sure your token is valid. Then run the script again.")
        sys.exit(1)

    print("\nAnalyzing voices. This can take a while on CPU "
          "(longer than the transcription itself)...\n")

    diarization = pipeline(WAV_FILENAME)

    # pyannote.audio 4.x returns a 'DiarizeOutput' wrapper; 3.x returned the
    # annotation directly. Pull out the timeline of who-spoke-when either way.
    # 'exclusive_speaker_diarization' removes overlapping speech, which gives the
    # cleanest one-speaker-per-moment timeline for matching to transcript text.
    if hasattr(diarization, "exclusive_speaker_diarization"):
        annotation = diarization.exclusive_speaker_diarization
    elif hasattr(diarization, "speaker_diarization"):
        annotation = diarization.speaker_diarization
    else:
        annotation = diarization

    # Flatten the result into simple (start, end, speaker) tuples.
    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append((turn.start, turn.end, speaker))

    speaker_count = len({t[2] for t in turns})
    print(f"Found {speaker_count} distinct speaker(s) across {len(turns)} speaking turns.\n")
    return turns


def transcribe_audio():
    """Transcribe WHAT was said. Returns Whisper's list of timed text segments."""
    print("=" * 60)
    print("STEP 3 of 4: Transcribing the audio with Whisper...")
    print("(The first run downloads the 'base' model, ~140 MB. Please wait.)")
    print("=" * 60)

    # Load the small-but-capable "base" model. Runs on CPU; no internet needed after download.
    model = whisper.load_model("base")

    print("\nTranscribing now. This can take a few minutes depending on the")
    print("length of the Space and the speed of your computer...\n")

    # fp16=False keeps things stable on computers without a compatible GPU.
    result = model.transcribe(WAV_FILENAME, fp16=False, verbose=False)
    return result["segments"]


def format_timestamp(seconds):
    """Turn a number of seconds (e.g. 83.5) into a clean [HH:MM:SS] string."""
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"


def speaker_for_segment(seg_start, seg_end, turns):
    """Pick the speaker whose talking-time overlaps this text segment the most."""
    best_speaker = "SPEAKER_??"
    best_overlap = 0.0
    for turn_start, turn_end, speaker in turns:
        # Length of time the two intervals overlap (0 if they don't).
        overlap = min(seg_end, turn_end) - max(seg_start, turn_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = speaker
    return best_speaker


def build_transcript(segments, turns):
    """Merge text + speakers into paragraphs, save to transcript.txt, return the text."""
    print("=" * 60)
    print("STEP 4 of 4: Merging speakers with the transcript...")
    print("=" * 60)

    # First, tag every Whisper text segment with its most-likely speaker.
    tagged = []
    for segment in segments:
        text = segment["text"].strip()
        if not text:
            continue
        speaker = speaker_for_segment(segment["start"], segment["end"], turns)
        tagged.append((segment["start"], segment["end"], speaker, text))

    # Now group consecutive segments into paragraphs. We start a NEW paragraph when:
    #   - the speaker changes, OR
    #   - there's a noticeable pause, OR
    #   - the current paragraph has gotten long.
    PAUSE_SECONDS = 2.0
    MAX_PARAGRAPH_CHARS = 500

    paragraphs = []        # each item: (start_time, speaker, text)
    cur_words = []
    cur_start = None
    cur_speaker = None
    prev_end = None

    for seg_start, seg_end, speaker, text in tagged:
        gap = (seg_start - prev_end) if prev_end is not None else 0
        cur_length = len(" ".join(cur_words))

        start_new = (
            cur_speaker is None
            or speaker != cur_speaker
            or gap >= PAUSE_SECONDS
            or cur_length >= MAX_PARAGRAPH_CHARS
        )

        if start_new and cur_words:
            paragraphs.append((cur_start, cur_speaker, " ".join(cur_words)))
            cur_words = []

        if not cur_words:
            cur_start = seg_start
            cur_speaker = speaker

        cur_words.append(text)
        prev_end = seg_end

    if cur_words:
        paragraphs.append((cur_start, cur_speaker, " ".join(cur_words)))

    # Format each paragraph as:  [HH:MM:SS] SPEAKER_01: text...
    blocks = [
        f"{format_timestamp(start)} {speaker}: {text}"
        for start, speaker, text in paragraphs
    ]
    transcript_text = "\n\n".join(blocks)

    # Save to a clean UTF-8 text file.
    with open(TRANSCRIPT_FILENAME, "w", encoding="utf-8") as f:
        f.write(transcript_text + "\n")

    print(f"\nTranscription complete! Saved to '{TRANSCRIPT_FILENAME}'.")
    print("\nHere's a short preview:\n")
    print(transcript_text[:600] + ("..." if len(transcript_text) > 600 else ""))
    return transcript_text


def main():
    # Load HF_TOKEN (and any other vars) from a local .env file if present.
    load_dotenv()

    # Get the Space URL from a command-line argument, or ask for it.
    if len(sys.argv) > 1:
        space_url = sys.argv[1].strip()
    else:
        space_url = input("Paste the X (Twitter) Space URL and press Enter:\n> ").strip()

    if not space_url:
        print("No URL provided. Exiting.")
        sys.exit(1)

    # Grab the token up front so we fail fast if it's missing.
    hf_token = get_hf_token()

    download_audio(space_url)
    convert_to_wav()
    turns = diarize_audio(hf_token)
    segments = transcribe_audio()
    build_transcript(segments, turns)

    print("\nAll done! Open 'transcript.txt' to read the full transcription.")
    print("Tip: the labels are generic (SPEAKER_01, ...). Find-and-replace them with")
    print("real names (e.g. SPEAKER_01 -> Host) once you know who's who.")


if __name__ == "__main__":
    main()
