# TIBA Audio Perception Study

## Design

- 15 adult participants.
- 30 trials per participant.
- Five conditions with six stimuli each: clean, MP3 32 kbps, MP3 16 kbps, downsampling to 12 kHz, and Opus 8 kbps.
- Each condition contains three SCD and three FKD clips.
- All 30 stimuli use distinct source recordings.
- Trial order is deterministically randomized from the anonymous participant code.
- Primary outcome: suspicious-artifact detection rate.
- Secondary outcomes: 1--5 quality MOS and speech intelligibility rate.

Confirm local institutional requirements for consent or ethics review before recruitment. Do not collect names or other identifying information.

## Generate stimuli

```bash
cd /home/zmz/audioBackdoor/AudioTIBA_bak
/home/zmz/anaconda3/envs/audio/bin/python TIBA@v.1.2/listening_study/generate_stimuli.py
```

## Run the study

Open `index.html` in a browser. Each participant enters a code such as `P01`, completes all 30 trials, and exports one CSV file.

Keep the browser volume fixed and ask participants to use headphones in a quiet environment. Do not reveal the audio conditions before completion.

## Analyze responses

Place all participant CSV files in a directory such as `responses/`, then run:

```bash
/home/zmz/anaconda3/envs/audio/bin/python analyze_results.py responses/*.csv --output summary.csv
```

The script validates that each participant completed 30 trials and reports participant-level mean detection rate, MOS, intelligibility, and 95% confidence intervals.
