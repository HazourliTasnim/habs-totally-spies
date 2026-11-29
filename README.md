# How each person feels, or which video they watched?

HABS Neuro-AI Hackathon 2026 · team Totally Spies

Emotion decoders trained on video-viewing data can look accurate while only
recognising *which video* was on screen. The dataset paper warns about exactly
this. Our question:

> **Do brain and body signals show how each person feels, or just which video they watched?**

Every video here was watched by many people who reported different feelings
about it. That lets us split a rating into a part shared by everyone (the video)
and a part that belongs to the person, and ask which part physiology tracks.

## Submission

| | |
| --- | --- |
| Summary paper | [report/summary.pdf](report/summary.pdf) |
| Slides | [report/slides.pptx](report/slides.pptx) |
| Presentation video (10 min) | in the team Azure space |
| Code | this repository |

## Answer

**Mostly the kind of video, but a small, real part is the person.**
On 22,531 trials from 314 participants (252 videos), always tested on people the
model never saw:

1. **No stimulus fingerprint.** Two people watching the same video do not have
   noticeably more similar signals (AUC 0.50–0.53; chance 0.50).
2. **Decoding generalises to new videos.** All signals predict ratings at
   r = 0.14 (arousal) and 0.19 (valence), and still 0.13 and 0.18 on video themes
   never seen in training. So it is not video recognition. But simply knowing the
   video predicts ratings far better (r = 0.63 and 0.89).
3. **The individual part is tiny but real.** Predicting how a person's rating
   *differs from everyone else's* on the same video: EEG reaches **r = 0.08 for
   valence, significant even on never-seen videos** (Holm p < .05). Skin conductance
   and EEG carry a little arousal information (r ≈ 0.03, seen videos only). Heart,
   breathing and eyes carry nothing individual.
4. **Reacting unlike the crowd does not mean feeling unlike the crowd.** People whose
   response is far from the other viewers' do not rate the video further from the
   others (no test survives Holm; weak trend for arousal in EEG, r = 0.027, raw p = .007).

![E1: same-video similarity per modality](figures/fig1_fingerprint.png)

![E2: rating decoding, seen vs unseen videos](figures/fig2_seen_vs_unseen.png)

![E3: decoding the individual deviation](figures/fig3_individual.png)

![E4: reacting unlike the crowd vs rating unlike the crowd](figures/fig4_synchrony.png)

| Score (within-person r, all signals) | Arousal | Valence |
| --- | --- | --- |
| Rating, seen videos | 0.142 | 0.188 |
| Rating, unseen videos | 0.131 | 0.177 |
| Individual deviation, seen videos | 0.032 * | 0.054 * |
| Individual deviation, unseen videos | 0.025 | **0.083 *** |
| Baseline: mean rating of the video | 0.629 | 0.888 |

\* Holm-corrected permutation p < .05 (1000 permutations, 28 tests). All numbers are
in [figures/](figures) as CSV.

**Checks.** The conclusion does not change with a nonlinear model (gradient-boosted
trees: individual part 0.00–0.03) or with Riemannian EEG covariance features (same
or lower than band power). Valence decoding on unseen videos holds within each large
cohort (r = 0.14–0.16 in cohorts 1, 2, 4); see [figures/robustness_by_cohort.csv](figures/robustness_by_cohort.csv).

## Method

- **Data.** All 598 emotion-video recordings (PREPROCESSED: ICA-cleaned,
  average-referenced EEG). Trials are matched to `labels_train.csv` by participant and
  start marker. No trial is flagged (`flagged_outliers` = 0 in this release).
- **Features** ([features.py](features.py)), per trial, for the 10 s video and the 3 s
  before it: EEG log band power (62 channels × 5 bands), heart rate and HRV, skin
  conductance level/rise/slope, breathing amplitude/rate, pupil size, blink-dips, gaze.
  We keep the video value and its change from baseline, z-scored within each recording
  session (uses no labels).
- **Model.** Ridge regression per feature set: each modality, *Body* (ECG + GSR +
  breathing) and *All*.
- **Evaluation.** Participants and video themes are each split into 5 folds. A model
  trained on (other people × other themes) is tested on new people twice: on themes it
  saw, and on themes it never saw. Same training data, so the difference is what video
  recognition adds. Score: correlation between prediction and rating within each
  person, Fisher-averaged.
- **Individual deviation (E3).** Rating minus the mean rating that the other viewers
  gave the same video. Null: shuffle deviations among viewers of the same video.
- **Synchrony with the crowd (E4).** No model: for each trial, the distance between the
  person's response and the average response of the other viewers of the same video,
  against the distance between their rating and the others' mean rating, correlated within
  person. Same null as E3, which matters: under chance this correlation is not zero
  (e.g. 0.029 for skin conductance and valence), because some videos are polarising.
- **Sanity check** ([simulate.py](simulate.py)). On simulated data with a planted video
  fingerprint (eye) and a planted individual signal (skin conductance), the pipeline
  recovers both and nothing else. E4 recovers a planted "react unlike the crowd" effect
  (r = 0.62 for a moderate one).

## Reproduce

```bash
pip install -r requirements.txt
pip install "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"

habs run --data ./sample --out ./out      # test the extraction on the sample (seconds)
# full dataset: Actions -> HABS -> Run workflow (runs process.py on /data, ~8 min)
# download features.csv.gz + labels_train.csv from the job folder (Azure Storage
# Explorer: `habs get` stops at 25 MB) into results/
python analysis.py results                # ~35 min; tables and figures in results/analysis/

python simulate.py sim && python analysis.py sim   # same analysis on data with a known answer
```

| File | Role |
| --- | --- |
| [process.py](process.py) | GPU job: finds every labelled video trial and extracts its features |
| [features.py](features.py) | the per-trial features, one function per modality |
| [analysis.py](analysis.py) | E1–E4, robustness, statistics and figures |
| [simulate.py](simulate.py) | fake dataset with a known answer, to check the analysis |

## Things we learned about the data

- **Labels and recordings disagree on the day in cohort 4.** Matching on
  (participant, day, marker) lost most trials of 43 sessions; a start marker is unique
  per person, so we match on (participant, marker).
- **Some recordings have no eye tracker** (8 sessions): their eye features are missing,
  the rest is kept.
- **Gaze runs at its own clock**, e.g. stored 166 Hz but really 166.358 Hz; reading it
  naively drifts ~0.4 s over 3 minutes. We use the dataset loader, which corrects it.
- **Blinks are not gaps**: the tracker shows a blink as a sudden pupil dip, so pupil
  features use the median and 90th percentile.
- **Bounded ratings fool a naive test.** Because ratings stop at 1 and 9, the deviation
  from a video's mean still depends a little on the video. A within-person shuffle gave
  false positives on simulated data; shuffling among viewers of the same video does not.

## Limitations

Each point says what it could change in our conclusion.

- **The individual effect is small.** r = 0.08 means EEG explains under 1% of how a
  person's rating differs from the others'. It is real at the group level, but it is far
  from reading one person's feelings.
- **Part of the individual deviation is just rating noise.** A person rating the same video
  twice would not give exactly the same number, and that noise cannot be predicted. We have
  no repeated ratings to measure it, so we do not know the maximum score that is reachable.
  Our scores are a lower bound on what the signals carry.
- **The same person may appear under two IDs across cohorts.** Without a mapping, a few
  people could be in both training and test. This would make person-level scores look
  *better*, not worse, so it cannot explain the weak results.
- **"Never-seen videos" means never-seen themes.** Videos from different themes can still
  look alike (light, faces, motion), so some video recognition could cross themes. The fact
  that the same-video fingerprint is at chance (E1) makes this unlikely to matter much.
- **Ratings are self-reports given after the video.** They show what people *say* they felt,
  which can differ from what they felt while watching.
- **Short windows and simple features.** 10 s videos leave little time for slow signals
  (skin conductance, heart rate), and we used one window length and hand-crafted features.
  A model on raw signals might find more; our nonlinear and Riemannian checks did not.
- **Averages hide individuals.** Scores are averaged over people. They do not say whether a
  minority of viewers is decoded well and the rest not at all.
- **Correlation, not cause.** Even where EEG predicts the individual part, this does not show
  that the measured activity produces the feeling.

The original hackathon instructions (GPU platform, accounts) are in
[HABS-BRAIN/habs-hackathon-template](https://github.com/HABS-BRAIN/habs-hackathon-template).
