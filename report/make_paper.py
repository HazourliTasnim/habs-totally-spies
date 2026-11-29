"""Build report/summary.pdf (the hackathon short paper) with reportlab."""
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

REPO = Path(sys.argv[1])
OUT = REPO / "report" / "summary.pdf"
OUT.parent.mkdir(exist_ok=True)

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Times-Roman", fontSize=10.5, leading=13.6,
                      alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=10,
                    spaceAfter=4, textColor=colors.HexColor("#0b0b0b"))
h2 = ParagraphStyle("h2", parent=h1, fontSize=10.5, spaceBefore=6, spaceAfter=2)
title = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=16, leading=20,
                       spaceAfter=6)
meta = ParagraphStyle("meta", parent=body, alignment=1, fontSize=10, textColor=colors.HexColor("#52514e"))
abstract = ParagraphStyle("abs", parent=body, fontSize=10, leading=13, leftIndent=0.8 * cm,
                          rightIndent=0.8 * cm)
caption = ParagraphStyle("cap", parent=body, fontSize=9, leading=11.5, textColor=colors.HexColor("#333333"))

P = lambda t, s=body: Paragraph(t, s)


def figure(path, width_cm, text):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, Spacer(1, 3), P(text, caption), Spacer(1, 6)])


story = [
    P("Do brain and body signals show how each person feels, or just which video they watched?", title),
    P("Tasnim Hazourli and team Totally Spies &middot; HABS Neuro-AI Hackathon 2026 &middot; "
      "Universit&eacute; Paris-Saclay", meta),
    P("Code: github.com/HazourliTasnim/habs-totally-spies", meta),
    Spacer(1, 6),
    P("<b>Abstract.</b> Emotion decoders trained on video-viewing data can appear accurate while only "
      "recognising the stimulus. We asked whether multimodal physiology (64-channel EEG, ECG, skin "
      "conductance, respiration, pupil and gaze) tracks how each person feels, or only which video they "
      "watched. From all 598 emotion-video recordings of the HABS dataset we extracted 650 features per "
      "10-s video trial and analysed 22,531 rated trials from 314 participants and 252 videos. Every model "
      "was tested on participants never seen in training, and video themes were split so that the same "
      "training set could be tested on seen and on never-seen videos. We also defined the individual part "
      "of a rating as its deviation from the mean rating other viewers gave the same video, tested against "
      "a null that shuffles deviations among viewers of the same video. Physiology carried no measurable "
      "stimulus fingerprint (same-video AUC 0.50-0.53) and its rating decoding generalised to unseen "
      "videos (within-person r = 0.13 arousal, 0.18 valence, against 0.14 and 0.19 on seen videos), but it "
      "was far weaker than simply knowing the video (r = 0.63 and 0.89). The individual part was small but "
      "real: EEG predicted how much more or less pleasant a person found a video than other viewers did, "
      "r = 0.08 on never-seen videos (Holm-corrected permutation p &lt; .05); heart, breathing and eye "
      "signals carried no individual information. People whose physiological response departed from the "
      "other viewers' did not rate the video further from them (no test survived correction). Conclusions held with nonlinear models, Riemannian EEG "
      "features and within cohorts. Brain and body signals mostly reflect the kind of video; the "
      "person-specific part is detectable mainly in EEG and explains under 1% of individual variation.",
      abstract),

    P("1. Introduction", h1),
    P("A tempting shortcut in affective computing is to label each stimulus with an emotion and train a "
      "decoder to recover that label from physiology. When the same stimuli appear in training and test, "
      "high accuracy may reflect recognition of the stimulus (its luminance, motion, sound) rather than "
      "the viewer's emotional state, a problem the HABS dataset paper itself documents for FACED. The HABS "
      "dataset is unusually suited to separating the two: each video was watched by many people who rated "
      "it differently, so a rating can be split into a shared part, set by the video, and a part that "
      "belongs to the viewer."),
    P("We therefore asked one focused question: <b>do brain and body signals show how each person feels, "
      "or just which video they watched?</b> We answer it with three experiments. E1 asks, without any "
      "model, whether two people's signals are more alike when they watch the same video. E2 asks whether "
      "rating decoding survives when the test videos were never seen in training. E3 asks whether "
      "physiology predicts the part of a rating that differs from everyone else's rating of the same "
      "video, which by construction is not explained by the video. E4 asks, again without a model, "
      "whether reacting unlike the crowd goes with feeling unlike the crowd."),

    P("2. Methods", h1),
    P("2.1 Data", h2),
    P("We used all 598 emotion-video recordings (PREPROCESSED: 62 EEG channels band-passed 0.5-48 Hz, "
      "average-referenced and ICA-cleaned with ICLabel; ECG, respiration and skin conductance notch-filtered; "
      "gaze and pupil from Pupil Labs Neon). Recordings were read with the dataset loader, which corrects "
      "the gaze stream's true sampling rate (for example 166.358 Hz stored as 166 Hz). Video onsets were "
      "taken from the BDF annotations and matched to <i>labels_train.csv</i> by participant and start "
      "marker, which we verified to be unique per participant among the 27,248 labelled trials. Matching "
      "on recording day instead would have lost most trials of 43 cohort-4 sessions, whose label day does "
      "not match the recording day. No trial carries <i>flagged_outliers</i> = 1 in this release. "
      "Trials whose 10-s video was not fully recorded were dropped. The final set has 22,531 trials with "
      "valence and arousal ratings (1-9) from 314 participants in five cohorts."),
    P("2.2 Features", h2),
    P("For each trial we computed features in the 10-s video window and in the 3 s before onset. "
      "<b>EEG:</b> log power in delta (1-4 Hz), theta, alpha, beta and gamma (30-45 Hz) for 62 channels "
      "(Welch, 1-s segments). <b>ECG:</b> R peaks (5-30 Hz band, automatic polarity, inter-beat intervals "
      "more than 30% from the median rejected), heart rate, its slope, SDNN and RMSSD. <b>Skin "
      "conductance:</b> level, slope and largest rise at 10 Hz. <b>Respiration:</b> amplitude and rate "
      "(0.1-1 Hz). <b>Eye:</b> pupil median, 90th percentile and slope, blink-dip fraction, gaze dispersion "
      "and speed; the tracker shows blinks as pupil dips rather than gaps, so pupil statistics are robust "
      "ones. Each feature enters as its video value and its change from baseline (650 features), robustly "
      "z-scored within its own recording session; this uses no labels and removes between-person offsets. "
      "Eight sessions without an eye tracker keep their other features."),
    P("2.3 Evaluation", h2),
    P("Participants and video themes (84 themes of three videos each) were assigned to five folds each. "
      "For fold <i>k</i>, a model was trained on participants and themes outside fold <i>k</i>, then "
      "tested on the participants of fold <i>k</i> twice: on themes it had seen in training, and on the "
      "themes of fold <i>k</i>, which it had never seen. Both test sets share the same training set, so "
      "their difference measures what stimulus recognition adds. The model was ridge regression with "
      "internally cross-validated penalty, fitted per feature set: each modality, <i>Body</i> (ECG, skin "
      "conductance, respiration) and <i>All</i>. The score was the Pearson correlation between prediction "
      "and rating computed within each test participant and Fisher-averaged across participants, which "
      "removes personal use of the rating scale. As a reference we report the same score for the mean "
      "rating that training participants gave each seen video."),
    P("<b>E1 (fingerprint).</b> For 195,525 random triplets of trials from different people (two watching "
      "the same video, one another video) we correlated the feature vectors and report the AUC for "
      "separating same-video from different-video pairs. <b>E3 (individual part).</b> The target is the "
      "rating minus the mean rating that the other viewers gave the same video (training viewers only, "
      "for training rows). Chance was estimated with 1000 permutations that shuffle deviations among "
      "viewers of the same video, which preserves anything tied to the video, including rating-scale "
      "ceiling effects. P values were Holm-corrected over all 28 E3 tests. <b>E4 (synchrony with the "
      "crowd).</b> For each trial, the RMS distance between the person's feature vector and the mean "
      "vector of the other viewers of the same video (log), against the absolute distance between their "
      "rating and the other viewers' mean rating; within-person correlation, same null, Holm over 14 tests."),
    P("<b>Validation on simulated data.</b> Before touching real labels we ran the full pipeline on a "
      "synthetic dataset with a planted video fingerprint in the eye features and a planted individual "
      "arousal signal in skin conductance. It recovered both (fingerprint AUC 0.92; individual r = 0.36) and "
      "nothing else; E4 recovered a planted react-unlike-the-crowd effect (r = 0.62 for a moderate one). "
      "This step also exposed a flaw in our first null: shuffling within participant gave "
      "false positives because bounded ratings make the deviation slightly video-dependent."),

    P("3. Results", h1),
    figure(REPO / "figures/fig1_fingerprint.png", 9.5,
           "<b>Figure 1.</b> E1. AUC for separating same-video from different-video pairs of trials from "
           "different people, by feature set (0.5 = no fingerprint). Values are significant given 195,525 "
           "pairs but small."),
    P("<b>No stimulus fingerprint.</b> Two people watching the same video had only marginally more similar "
      "physiology than two people watching different videos (Figure 1). EEG carried the most (AUC 0.522), "
      "skin conductance and eye features essentially none (0.501 and 0.502). Session-wise normalisation "
      "and a 10-s window leave physiology far from a copy of the stimulus."),
    figure(REPO / "figures/fig2_seen_vs_unseen.png", 15.5,
           "<b>Figure 2.</b> E2. Within-person correlation between predicted and reported ratings for new "
           "participants, on videos whose theme was seen in training (blue) or never seen (orange), with the "
           "same training set."),
    P("<b>Rating decoding generalises to new videos, but is weak.</b> All signals together predicted ratings "
      "at r = 0.142 (arousal) and 0.188 (valence) on seen videos and kept most of it on never-seen videos "
      "(0.131 and 0.177; Figure 2). EEG was the best single modality for valence (0.164 / 0.126) and skin "
      "conductance the best for arousal (0.095 / 0.129), matching the textbook roles of cortical activity "
      "and sympathetic arousal. Only EEG lost a noticeable share on unseen videos. Yet the mean rating of "
      "the video alone reached r = 0.629 (arousal) and 0.888 (valence): what physiology decodes is a small "
      "fraction of what the identity of the video explains."),
    figure(REPO / "figures/fig3_individual.png", 15.5,
           "<b>Figure 3.</b> E3. Within-person correlation between predicted and actual deviation of a "
           "person's rating from other viewers' ratings of the same video. * Holm-corrected permutation "
           "p &lt; .05 (null: shuffle among viewers of the same video)."),
    P("<b>The individual part is small but real.</b> Physiology predicted the person-specific deviation "
      "above chance for valence with EEG (r = 0.051 seen, 0.082 never-seen videos) and with all signals "
      "(0.054 and 0.083), and for arousal with EEG, skin conductance, <i>Body</i> and <i>All</i> on seen "
      "videos (r = 0.028-0.032; Figure 3, Table 1). Heart, respiration and eye features carried no "
      "individual information. The EEG valence effect survives on videos never seen in training, so it "
      "cannot come from learning video-specific patterns."),
]

rows = [["Within-person r, all signals", "Arousal", "Valence"],
        ["Rating, seen videos", "0.142", "0.188"],
        ["Rating, never-seen videos", "0.131", "0.177"],
        ["Individual deviation, seen videos", "0.032 *", "0.054 *"],
        ["Individual deviation, never-seen videos", "0.025", "0.083 *"],
        ["Reference: mean rating of the video", "0.629", "0.888"]]
t = Table(rows, colWidths=[8 * cm, 2.6 * cm, 2.6 * cm])
t.setStyle(TableStyle([
    ("FONT", (0, 0), (-1, -1), "Times-Roman", 9.5), ("FONT", (0, 0), (-1, 0), "Times-Bold", 9.5),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
    ("LINEABOVE", (0, -1), (-1, -1), 0.3, colors.grey), ("TOPPADDING", (0, 0), (-1, -1), 2),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
story += [KeepTogether([t, Spacer(1, 3), P("<b>Table 1.</b> Main scores, 22,531 trials, 314 participants. "
                                           "* Holm-corrected permutation p &lt; .05.", caption)]),
          Spacer(1, 6)]

story += [
    figure(REPO / "figures/fig4_synchrony.png", 15.5,
           "<b>Figure 4.</b> E4. Within-person correlation between how far a person's response is from the "
           "other viewers' and how far their rating is (bars), and its mean under the null (black ticks)."),
    P("<b>Reacting unlike the crowd does not mean feeling unlike the crowd.</b> No E4 test survived "
      "correction (Figure 4). The strongest, arousal with EEG and with all signals, reached r = 0.027 "
      "(raw p = .007, Holm p = .08). The null mattered here: under chance the correlation was not zero, "
      "e.g. 0.029 for skin conductance and valence, matching the observed 0.028, because some videos "
      "are polarising for both signals and ratings. A naive test against zero would have reported it."),
    P("<b>Robustness.</b> On the first extraction run (21,744 trials) we compared ridge with gradient-boosted "
      "trees and band power with Riemannian EEG features (theta, alpha and beta covariances projected to "
      "the tangent space at each session's own mean). Trees decoded ratings slightly better (valence 0.208 "
      "/ 0.161) but the individual part stayed at 0.00-0.03; Riemannian features matched or trailed band "
      "power. Within cohorts, valence decoding on never-seen videos held in the three large cohorts "
      "(r = 0.143, 0.164 and 0.161 in cohorts 1, 2 and 4); cohort 3 (30 participants) was too small to be "
      "stable."),

    P("4. Discussion", h1),
    P("Our answer is mostly the kind of video, with a small, real contribution of the person. Three points "
      "support it. First, the decoders are not stimulus recognisers in the narrow sense: there is almost no "
      "same-video fingerprint, and scores barely drop on never-seen videos. What they capture is the "
      "<i>kind</i> of video: what makes most people find a clip unpleasant or exciting shows up in their "
      "physiology in a similar way. Second, this shared part is small next to the information in the "
      "stimulus label: knowing the video predicts a valence rating with r = 0.89, physiology with r = 0.18. "
      "A system meant to read individual feelings must therefore beat a stimulus baseline, not chance. "
      "Third, the person-specific part is detectable mainly in EEG and mainly for valence. With r = 0.08 it "
      "explains under 1% of individual variation: real at the population level, far too weak to read a "
      "single person's feeling."),
    P("Arousal behaves differently: skin conductance carries the shared part well, but its individual part "
      "does not survive on never-seen videos. A likely reason is timing: skin conductance and heart rate "
      "respond over several seconds, and a 10-s video followed by a rating screen leaves little room for "
      "them. The method itself, testing on unseen people <i>and</i> unseen videos with one training set, "
      "and a null that shuffles among viewers of the same stimulus, is transferable to any dataset where "
      "stimuli are shared across viewers."),
    P("<b>Limitations.</b> Ratings are reports given after the video, not direct measures of experience. "
      "Some people took part in several cohorts under different IDs; without a mapping a few could appear in "
      "both training and test, which would inflate, not deflate, our person-level scores. We used one "
      "window length and mostly linear models on hand-crafted features; a deep model on raw signals might "
      "find more, although our nonlinear and Riemannian checks did not. Effects are averaged over people "
      "and say nothing about whether a minority is well decoded."),
    P("<b>Lessons.</b> Most of our time went into making labels and signals agree rather than into models: "
      "a day mismatch in one cohort, recordings without an eye tracker, last trials cut by the recording "
      "end, a gaze clock that differs from its header, blinks that look like pupil constriction. Running "
      "the whole analysis on simulated data with known answers before using real labels caught a "
      "statistical flaw that would otherwise have produced false positives."),
]

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="How each person feels, or which video they watched?",
                        author="Tasnim Hazourli, team Totally Spies")


def page_number(canvas, doc_):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#8a8984"))
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, str(doc_.page))


doc.build(story, onFirstPage=page_number, onLaterPages=page_number)
print(OUT)
