// Builds report/slides.pptx for the HABS hackathon talk (10-minute video, 3 speakers).
// usage: NODE_PATH=<node_modules> node report/make_deck.js <repo> <pptx-skill>/scripts/apply_theme.js
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const sharp = require("sharp");
const QRCode = require("qrcode");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.argv[3]);

const REPO = process.argv[2];
const OUT = path.join(REPO, "report", "slides.pptx");
const REPO_URL = "https://github.com/HazourliTasnim/habs-totally-spies";

// ------------------------------------------------------------------ data (from figures/*.csv)
function csv(name) {
  const [head, ...rows] = fs.readFileSync(path.join(REPO, "figures", name), "utf8").trim().split("\n");
  const cols = head.split(",");
  return rows.map((r) => Object.fromEntries(r.split(",").map((v, i) => [cols[i], isNaN(+v) || v === "" ? v : +v])));
}
const E1 = csv("e1_fingerprint.csv");
const E23 = csv("e2_e3_decoding.csv");
const E4 = csv("e4_synchrony.csv");
const ROB = csv("robustness_by_cohort.csv");
const MODS = ["EEG", "ECG", "GSR", "Resp", "Eye", "Body", "All"];
const MOD_LABEL = { EEG: "EEG", ECG: "Heart", GSR: "Skin", Resp: "Breath", Eye: "Eyes", Body: "Body (all 4)", All: "All signals" };
const pick = (rows, target, f) => rows.find((r) => r.target === target && r.features === f);
const r2 = (x) => Math.round(x * 100) / 100;

// ------------------------------------------------------------------ theme
// Dark deck: dk1 is the background, lt1 the text, dk2 the cards, lt2 muted text.
const THEME = {
  name: "Totally Spies Night",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0E1124", lt1: "FFFFFF", dk2: "1A1F3E", lt2: "9AA3C7",
    accent1: "4EA8FF", accent2: "FF7A45", accent3: "2ED3A0", accent4: "FFC233",
    accent5: "B48CFF", accent6: "2A3158", hlink: "4EA8FF", folHlink: "9AA3C7",
  },
};
const H = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "How each person feels, or which video they watched?";
pres.author = "Team Totally Spies";
const C = pres.SchemeColor;
const BG = C.text1, INK = C.background1, CARD = C.text2, MUTED = C.background2;
const BLUE = C.accent1, ORANGE = C.accent2, GREEN = C.accent3, AMBER = C.accent4, VIOLET = C.accent5, LINE = C.accent6;

// ------------------------------------------------------------------ images
async function icon(name, hex, px = 256) {
  const svg = renderToStaticMarkup(React.createElement(fa[name], { size: px })).replace(/currentColor/g, "#" + hex);
  const buf = await sharp(Buffer.from(svg)).resize(px, px, { fit: "contain", background: { r: 0, g: 0, b: 0, alpha: 0 } })
    .png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// Five stylised signal traces (EEG, heart, skin, breathing, pupil) for the title slide.
async function waveform() {
  const W = 1600, Hh = 900, rows = 5, cols = ["4EA8FF", "FF7A45", "2ED3A0", "B48CFF", "FFC233"];
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  const gen = [
    (t) => 0.35 * Math.sin(t * 0.21) + 0.25 * Math.sin(t * 0.53) + 0.5 * rnd(),
    (t) => { const p = t % 90; return p < 3 ? -2.4 * Math.sin(p / 3 * Math.PI) : p < 8 ? 0.5 * Math.sin((p - 3) / 5 * Math.PI) : 0.06 * rnd(); },
    (t) => 1.4 / (1 + Math.exp(-(t - 700) / 60)) - 0.7 + 0.04 * rnd(),
    (t) => 0.9 * Math.sin(t * 0.03),
    (t) => (t % 330 < 12 ? -1.2 : 0.4 * Math.sin(t * 0.008)) + 0.03 * rnd(),
  ];
  const paths = gen.map((g, i) => {
    const y0 = (i + 0.5) * (Hh / rows);
    let d = "";
    for (let t = 0; t <= W; t += 3) d += (t ? "L" : "M") + t + "," + (y0 - g(t) * 45).toFixed(1);
    return `<path d="${d}" fill="none" stroke="#${cols[i]}" stroke-width="4" stroke-linejoin="round" opacity="0.85"/>`;
  }).join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${Hh}">${paths}</svg>`;
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}

async function qr(url) {
  const svg = await QRCode.toString(url, { type: "svg", margin: 1, color: { dark: "#0E1124", light: "#FFFFFF" } });
  return "image/png;base64," + (await sharp(Buffer.from(svg)).resize(600, 600).png().toBuffer()).toString("base64");
}

// ------------------------------------------------------------------ layouts
const SECTIONS = ["Question", "Method", "Results", "Lessons"];
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: BG },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.55, w: 7.6, h: 3.0, fontFace: THEME.headFontFace,
      fontSize: 38, bold: true, color: INK, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 4.85, w: 7.6, h: 1.3, fontSize: 18, color: MUTED,
      valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: BG },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.85, fontFace: THEME.headFontFace,
      fontSize: 28, bold: true, color: INK, valign: "middle", align: "left" }, text: "" } },
    { text: { text: "TOTALLY SPIES  ·  HABS NEURO-AI HACKATHON 2026", options: { x: 0.6, y: 7.02, w: 8, h: 0.28,
      fontSize: 9, color: MUTED, charSpacing: 2, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.45, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
});

// ------------------------------------------------------------------ helpers
const text = (s, t, o) => s.addText(t, { isTextBox: true, fontFace: THEME.bodyFontFace, color: INK, fontSize: 16,
  margin: 0, valign: "top", ...o });
const card = (s, x, y, w, h, fill = CARD, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.12, objectName: name });
const disc = (s, x, y, d, fill) => s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill } });
const iconDisc = (s, img, x, y, d, fill) => { disc(s, x, y, d, fill); s.addImage({ data: img, x: x + d * 0.24, y: y + d * 0.24, w: d * 0.52, h: d * 0.52 }); };
const stat = (s, x, y, w, num, label, color = ORANGE, size = 54) => {
  text(s, num, { x, y, w, h: size / 60, fontSize: size, bold: true, color });
  text(s, label, { x, y: y + size / 60 + 0.05, w, h: 1.0, fontSize: 14, color: MUTED });
};
const tracker = (s, current) => text(s, SECTIONS.flatMap((sec, i) => [
  { text: sec.toUpperCase(), options: { color: sec === current ? ORANGE : "5A6496", bold: true } },
  ...(i < SECTIONS.length - 1 ? [{ text: "   ›   ", options: { color: "5A6496" } }] : []),
]), { x: 0.6, y: 0.3, w: 8, h: 0.3, fontSize: 10, charSpacing: 2 });
const content = (title, section) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  tracker(s, section);
  return s;
};
const darkChart = (o) => ({
  catAxisLabelColor: "C9CFEA", valAxisLabelColor: H.lt2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 13, valAxisLabelFontSize: 11, valGridLine: { color: "262C50", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineColor: "3A4270", valAxisLineShow: false, dataLabelColor: "FFFFFF", dataLabelFontFace: "+mn-lt", dataLabelFontSize: 12,
  showValue: true, dataLabelFormatCode: "0.00", valAxisLabelFormatCode: "0.00", legendColor: "C9CFEA", legendFontFace: "+mn-lt",
  legendFontSize: 12, titleColor: "FFFFFF", titleFontFace: "+mn-lt", titleFontSize: 14, barGapWidthPct: 55, ...o,
});
const notes = (s, who, t) => s.addNotes(`[${who}]\n${t}`);
const S1 = "Speaker 1 – Tasnim", S2 = "Speaker 2", S3 = "Speaker 3";

async function main() {
  const I = {};
  const want = {
    brain: ["FaBrain", H.accent1], heart: ["FaHeartbeat", H.accent2], skin: ["FaHandHoldingWater", H.accent3],
    lungs: ["FaLungs", H.accent5], eye: ["FaEye", H.accent4], film: ["FaFilm", "FFFFFF"], user: ["FaUser", "FFFFFF"],
    spy: ["FaUserSecret", "FFFFFF"], db: ["FaDatabase", "FFFFFF"], server: ["FaServer", "FFFFFF"], cut: ["FaCut", "FFFFFF"],
    sliders: ["FaSlidersH", "FFFFFF"], table: ["FaTable", "FFFFFF"], flask: ["FaFlask", "FFFFFF"], bug: ["FaBug", H.dk1],
    check: ["FaCheck", "FFFFFF"], users: ["FaUsers", "FFFFFF"], clock: ["FaClock", "FFFFFF"], code: ["FaCode", "FFFFFF"],
    robot: ["FaRobot", "FFFFFF"], bulb: ["FaLightbulb", H.dk1], route: ["FaRoute", "FFFFFF"], finger: ["FaFingerprint", "FFFFFF"],
    scale: ["FaBalanceScale", "FFFFFF"], warn: ["FaExclamationTriangle", "FFFFFF"], layers: ["FaLayerGroup", "FFFFFF"],
    chart: ["FaChartBar", "FFFFFF"], id: ["FaIdCard", "FFFFFF"],
  };
  for (const [k, [n, c]] of Object.entries(want)) I[k] = await icon(n, c);
  const WAVE = await waveform();
  const QR = await qr(REPO_URL);

  // ================================================================ 1 title
  pres.addSection({ title: "Question" });
  let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Question" });
  s.addImage({ data: WAVE, x: 8.3, y: 1.2, w: 4.6, h: 5.1, transparency: 10, sizing: { type: "cover", w: 4.6, h: 5.1 } });
  ["EEG", "HEART", "SKIN", "BREATH", "PUPIL"].forEach((l, i) => text(s, l, { x: 8.3, y: 1.2 + i * 1.02 + 0.05, w: 1.2, h: 0.25,
    fontSize: 9, bold: true, charSpacing: 2, color: MUTED }));
  iconDisc(s, I.spy, 0.7, 0.6, 0.7, ORANGE);
  text(s, "HABS NEURO-AI HACKATHON 2026", { x: 1.6, y: 0.78, w: 6, h: 0.35, fontSize: 12, bold: true, charSpacing: 3, color: ORANGE });
  s.addText([{ text: "Do brain and body signals show " }, { text: "how each person feels", options: { color: ORANGE } },
    { text: ", or just " }, { text: "which video they watched", options: { color: BLUE } }, { text: "?" }], { placeholder: "title" });
  s.addText("Team Totally Spies · Tasnim Hazourli\nUniversité Paris-Saclay · November 2026", { placeholder: "body" });
  notes(s, S1, "Hi everyone, we are team Totally Spies. Our project asks one simple question. When an AI reads emotions " +
    "from brain and body signals, is it really reading how this person feels, or is it just recognising which video " +
    "they are watching?");

  // ================================================================ 2 problem
  s = content("An emotion decoder can be right for the wrong reason", "Question");
  // centre: signals -> model
  iconDisc(s, I.brain, 5.95, 2.05, 1.4, CARD);
  text(s, "Signals → model", { x: 5.15, y: 3.55, w: 3.0, h: 0.4, fontSize: 15, bold: true, align: "center", color: MUTED });
  s.addShape(pres.shapes.LINE, { x: 4.6, y: 2.75, w: 1.25, h: 0, line: { color: GREEN, width: 2.5, endArrowType: "triangle" }, flipH: true });
  s.addShape(pres.shapes.LINE, { x: 7.45, y: 2.75, w: 1.25, h: 0, line: { color: ORANGE, width: 2.5, endArrowType: "triangle" } });
  // left: hoped
  card(s, 0.6, 1.75, 3.9, 3.0);
  iconDisc(s, I.user, 0.9, 2.0, 0.75, GREEN);
  text(s, "WHAT WE HOPE IT LEARNS", { x: 1.8, y: 2.18, w: 2.6, h: 0.4, fontSize: 11, bold: true, charSpacing: 2, color: GREEN });
  text(s, "“This person feels afraid”", { x: 0.9, y: 2.95, w: 3.4, h: 0.8, fontSize: 22, bold: true, italic: true });
  text(s, "Signals follow the viewer’s own feeling, whatever the video.", { x: 0.9, y: 3.8, w: 3.4, h: 0.8, fontSize: 14, color: MUTED });
  // right: shortcut
  card(s, 8.8, 1.75, 3.9, 3.0);
  iconDisc(s, I.film, 9.1, 2.0, 0.75, ORANGE);
  text(s, "WHAT IT MAY LEARN", { x: 10.0, y: 2.18, w: 2.6, h: 0.4, fontSize: 11, bold: true, charSpacing: 2, color: ORANGE });
  text(s, "“This is the spider video”", { x: 9.1, y: 2.95, w: 3.4, h: 0.8, fontSize: 22, bold: true, italic: true });
  text(s, "Signals follow the video itself: its light, motion and sound.", { x: 9.1, y: 3.8, w: 3.4, h: 0.8, fontSize: 14, color: MUTED });
  // bottom banner
  card(s, 0.6, 5.2, 12.1, 1.45, "2A1A1A");
  iconDisc(s, I.warn, 0.9, 5.45, 0.95, ORANGE);
  text(s, [{ text: "Accuracy looks high, but nothing is learnt about the person. ", options: { bold: true } },
    { text: "The HABS dataset paper shows this shortcut happened on another public dataset (FACED). High accuracy alone does not prove emotion decoding.", options: { color: "E6C9BE" } }],
  { x: 2.1, y: 5.4, w: 10.3, h: 1.1, fontSize: 16, valign: "middle" });
  notes(s, S1, "Here is why this matters. Imagine a model that looks at someone's EEG and says: this person feels afraid. " +
    "That is what we hope it learns. But it may learn something much easier instead: this is the spider video. Every video " +
    "has its own light, motion and sound, and those leave traces in the signals. If the same videos are used for training and " +
    "testing, the model can get a high score just by recognising the video, and we learn nothing about the person. This is " +
    "not hypothetical: the HABS dataset paper shows it happened on another public dataset, FACED. So high accuracy alone does " +
    "not prove that we decode emotions.");

  // ================================================================ 3 idea: split the rating
  s = content("Same video, different feelings: split every rating in two", "Question");
  card(s, 0.6, 1.7, 7.6, 4.0);
  text(s, "ONE VIDEO · 16 VIEWERS · VALENCE RATING (1–9)", { x: 0.9, y: 1.9, w: 7, h: 0.3, fontSize: 11, bold: true, charSpacing: 2, color: MUTED });
  const x0 = 1.1, unit = 0.82, base = 4.6;                       // rating 1 at x0, rating 9 at x0 + 8*unit
  const X = (v) => x0 + (v - 1) * unit;
  s.addShape(pres.shapes.LINE, { x: X(1), y: base + 0.3, w: 8 * unit, h: 0, line: { color: "3A4270", width: 1.5 } });
  for (let v = 1; v <= 9; v++) text(s, String(v), { x: X(v) - 0.2, y: base + 0.38, w: 0.4, h: 0.3, fontSize: 12, align: "center", color: MUTED });
  const others = { 4: 2, 5: 5, 6: 6, 7: 2 };                       // 15 other viewers, mean 5.5
  Object.entries(others).forEach(([v, n]) => { for (let k = 0; k < n; k++) disc(s, X(+v) - 0.13, base - k * 0.3, 0.26, "5A6496"); });
  const mean = 83 / 15;
  s.addShape(pres.shapes.LINE, { x: X(mean), y: 2.4, w: 0, h: 2.5, line: { color: BLUE, width: 2.5, dashType: "dash" } });
  text(s, "others’ mean 5.5", { x: X(mean) - 2.1, y: 2.3, w: 2.0, h: 0.3, fontSize: 12, bold: true, align: "right", color: BLUE });
  disc(s, X(8) - 0.17, base - 0.04, 0.34, ORANGE);
  text(s, "this person: 8", { x: X(8) - 0.9, y: base - 0.5, w: 1.8, h: 0.3, fontSize: 12, bold: true, align: "center", color: ORANGE });
  s.addShape(pres.shapes.LINE, { x: X(mean), y: 2.8, w: X(8) - X(mean) - 0.05, h: 0, line: { color: ORANGE, width: 2.5, endArrowType: "triangle" } });
  text(s, "+2.5 person part", { x: X(mean) + 0.25, y: 2.38, w: 2.2, h: 0.35, fontSize: 15, bold: true, color: ORANGE });
  // equation
  const eq = [["8", "rating", INK], ["=", "", MUTED], ["5.5", "video part", BLUE], ["+", "", MUTED], ["2.5", "person part", ORANGE]];
  let ex = 8.6;
  eq.forEach(([n, l, c]) => {
    const w = l ? 1.05 : 0.45;
    text(s, n, { x: ex, y: 1.95, w, h: 0.9, fontSize: 44, bold: true, align: "center", color: c });
    if (l) text(s, l, { x: ex - 0.15, y: 2.85, w: w + 0.3, h: 0.3, fontSize: 12, align: "center", color: MUTED });
    ex += w;
  });
  card(s, 8.6, 3.5, 4.1, 2.2);
  text(s, [{ text: "The key test", options: { bold: true, color: ORANGE, breakLine: true } },
    { text: "Every one of the 252 videos was rated by many people. The video cannot explain the orange part, so if physiology tracks the person, it must predict it." }],
  { x: 8.85, y: 3.7, w: 3.6, h: 1.9, fontSize: 14, paraSpaceAfter: 4 });
  text(s, "Video part = mean rating of all other viewers of the same video (leave-one-out). Illustrative example.",
    { x: 0.6, y: 6.0, w: 12.1, h: 0.35, fontSize: 12, italic: true, color: MUTED });
  notes(s, S1, "So how do we tell the two apart? The key is a property of this dataset: every one of the 252 videos was " +
    "watched by many people, and they did not all feel the same. So we can split every rating into two parts. The first is " +
    "the video part: the average rating that everyone else gave to that video. The second is the person part: how far this " +
    "person is from the others. Here, most people found the video mildly pleasant, about 5.5, but this person gave 8: the " +
    "extra 2.5 is theirs. By construction, the video cannot explain this part. So if physiology really tracks the person, it " +
    "has to predict it. That is our central test.");

  // ================================================================ 4 data pipeline
  pres.addSection({ title: "Method" });
  s = content("From 351 GB of recordings to one table of 22,531 trials", "Method");
  const steps = [[I.db, "351 GB", "raw recordings\n598 emotion sessions"], [I.server, "GPU job", "runs where the data\nlives (HABS)"],
    [I.cut, "3 s + 10 s", "rest baseline +\nvideo window"], [I.sliders, "650", "features per trial\n(value + change)"],
    [I.table, "22,531", "trials · 314 people\n252 videos"]];
  steps.forEach(([img, big, small], i) => {
    const x = 0.6 + i * 2.5;
    card(s, x, 1.75, 2.15, 2.35, i === 4 ? "3A2418" : CARD);
    iconDisc(s, img, x + 0.2, 1.95, 0.62, i === 4 ? ORANGE : LINE);
    text(s, big, { x: x + 0.2, y: 2.7, w: 1.9, h: 0.55, fontSize: 26, bold: true, color: i === 4 ? ORANGE : INK });
    text(s, small, { x: x + 0.2, y: 3.25, w: 1.9, h: 0.8, fontSize: 12, color: MUTED });
    if (i < 4) text(s, "›", { x: x + 2.13, y: 2.6, w: 0.4, h: 0.6, fontSize: 30, bold: true, align: "center", color: LINE });
  });
  const mods = [[I.brain, "EEG", "62 channels × 5 bands\nICA-cleaned", BLUE], [I.heart, "Heart", "heart rate, HRV\n(clean beats only)", ORANGE],
    [I.skin, "Skin", "conductance level\nand rise", GREEN], [I.lungs, "Breathing", "rate and depth", VIOLET],
    [I.eye, "Eyes", "pupil, blinks,\ngaze movement", AMBER]];
  mods.forEach(([img, name, d, col], i) => {
    const x = 0.6 + i * 2.45;
    card(s, x, 4.4, 2.25, 1.75);
    s.addImage({ data: img, x: x + 0.22, y: 4.6, w: 0.5, h: 0.5 });
    text(s, name, { x: x + 0.85, y: 4.62, w: 1.35, h: 0.45, fontSize: 17, bold: true, color: col, valign: "middle" });
    text(s, d, { x: x + 0.22, y: 5.25, w: 1.95, h: 0.85, fontSize: 12, color: MUTED });
  });
  text(s, "Every feature is robust z-scored within its own recording session, without using any label.",
    { x: 0.6, y: 6.35, w: 12.1, h: 0.35, fontSize: 13, italic: true, color: MUTED });
  notes(s, S1, "Now the data. The full dataset is 351 gigabytes, and we could not download it, so our extraction script ran " +
    "directly on the HABS GPU platform, where the data lives. It read 598 emotion-video recordings and cut out every video " +
    "trial: 10 seconds of video and the 3 seconds of rest just before it. We compute 650 features from five kinds of signal: " +
    "EEG, heart, skin conductance, breathing and eyes. Every feature is normalised within its own recording session, without " +
    "using any label. In the end we have one table: 22,531 rated trials from 314 people and 252 videos. " +
    "I'll now hand over to [Speaker 2] for the method.");

  // ================================================================ 5 evaluation design
  s = content("Test on new people, on videos seen and never seen", "Method");
  text(s, "Each of 5 folds: one model, trained once…", { x: 0.6, y: 1.65, w: 8, h: 0.4, fontSize: 16, bold: true, color: MUTED });
  text(s, "OTHER THEMES", { x: 3.15, y: 2.2, w: 2.8, h: 0.3, fontSize: 11, bold: true, charSpacing: 2, align: "center", color: MUTED });
  text(s, "HELD-OUT THEMES", { x: 6.1, y: 2.2, w: 2.8, h: 0.3, fontSize: 11, bold: true, charSpacing: 2, align: "center", color: MUTED });
  [["OTHER PEOPLE", [["TRAIN", "353E77", INK], ["not used", "1A1F3E", MUTED]]],
   ["HELD-OUT PEOPLE", [["TEST · seen videos", H.accent1, H.dk1], ["TEST · never-seen videos", H.accent2, H.dk1]]]]
    .forEach(([rowLab, cells], r) => {
      const y = 2.6 + r * 1.35;
      s.addImage({ data: r ? I.user : I.users, x: 0.6, y: y + 0.4, w: 0.38, h: 0.38 });
      text(s, rowLab, { x: 1.1, y: y + 0.42, w: 2.0, h: 0.35, fontSize: 11, bold: true, charSpacing: 2, color: MUTED });
      cells.forEach(([lab, fill, ink], c) => {
        const x = 3.15 + c * 2.95;
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.8, h: 1.2, fill: { color: fill }, rectRadius: 0.1,
          line: { color: lab === "not used" ? "3A4270" : fill, dashType: lab === "not used" ? "dash" : "solid" } });
        text(s, lab, { x, y, w: 2.8, h: 1.2, fontSize: 16, bold: true, align: "center", valign: "middle", color: ink });
      });
    });
  card(s, 9.4, 2.2, 3.3, 3.0);
  text(s, [{ text: "…tested twice on the same new people.", options: { bold: true, breakLine: true } },
    { text: "If the model only recognised videos, the orange score would collapse. The gap blue → orange is what knowing the video adds." }],
  { x: 9.65, y: 2.4, w: 2.85, h: 2.7, fontSize: 14, paraSpaceAfter: 6 });
  const chips = [[I.chart, "Score", "within-person correlation r, Fisher-averaged (0 = none, 1 = perfect)"],
    [I.scale, "Null", "1,000 shuffles among viewers of the same video"], [I.layers, "Many tests", "Holm correction across signals and targets"]];
  chips.forEach(([img, h, d], i) => {
    const x = 0.6 + i * 4.1;
    iconDisc(s, img, x, 5.65, 0.6, LINE);
    text(s, [{ text: h + "  ", options: { bold: true, color: INK } }, { text: d, options: { color: MUTED } }],
      { x: x + 0.75, y: 5.6, w: 3.25, h: 0.75, fontSize: 12, valign: "middle" });
  });
  notes(s, S2, "Thank you. This slide is the core of our method. First, the people we test on are never seen in training. " +
    "Second, we also hold out whole video themes. So the same trained model is tested twice on the same new people: once on " +
    "videos it already saw, in blue, and once on videos it has never seen, in orange. If the model only recognised videos, " +
    "the orange score would collapse. We score with the correlation between prediction and rating within each person. For " +
    "significance we use 1,000 shuffles among people who watched the same video, and we correct for multiple tests.");

  // ================================================================ 6 simulation
  s = content("Before real data: does the method find a known answer?", "Method");
  card(s, 0.6, 1.7, 12.1, 1.15);
  iconDisc(s, I.flask, 0.85, 1.88, 0.8, VIOLET);
  text(s, [{ text: "We built fake data with a planted truth: ", options: { bold: true } },
    { text: "eye signals carry only the video, skin conductance carries only the person’s own feeling.", options: { color: "D6DAF0" } }],
  { x: 1.9, y: 1.75, w: 10.6, h: 1.05, fontSize: 17, valign: "middle" });
  [["0.92", "eye fingerprint found\n(same-video AUC, chance 0.50)", BLUE, "Planted video signal → found"],
   ["0.36", "personal signal in skin\nconductance found", ORANGE, "Planted person signal → found"],
   ["0", "false discoveries\nafter fixing our test", GREEN, "Nothing planted → nothing found"]].forEach(([n, l, col, tag], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 3.1, 3.9, 2.0);
    text(s, tag.toUpperCase(), { x: x + 0.3, y: 3.25, w: 3.4, h: 0.3, fontSize: 10, bold: true, charSpacing: 1, color: MUTED });
    stat(s, x + 0.3, 3.6, 3.4, n, l, col, 44);
  });
  card(s, 0.6, 5.35, 12.1, 1.3, "33291A");
  iconDisc(s, I.bug, 0.85, 5.55, 0.9, AMBER);
  text(s, [{ text: "It caught our own bug. ", options: { bold: true, color: AMBER } },
    { text: "Our first significance test gave false positives because ratings stop at 1 and 9. Shuffling only among viewers of the same video fixed it, before we looked at any real result.", options: { color: "EADFC4" } }],
  { x: 2.0, y: 5.45, w: 10.5, h: 1.1, fontSize: 15, valign: "middle" });
  notes(s, S2, "Before touching real labels, we wanted to be sure our method could find a known answer. So we built fake " +
    "data where we knew the truth: the eye signals carried only the video, and skin conductance carried only the person's " +
    "feeling. The pipeline found both: an eye fingerprint at 0.92, where chance is 0.50, and the personal signal in skin " +
    "conductance. It also caught our own mistake. Our first significance test gave false positives, because ratings stop at " +
    "1 and 9. Shuffling among viewers of the same video fixed it, and we fixed it before looking at real results.");

  // ================================================================ 7 E1
  pres.addSection({ title: "Results" });
  s = content("Result 1 · Physiology is not a copy of the video", "Results");
  const e1 = MODS.map((m) => E1.find((r) => r.features === m).same_video_auc);
  s.addChart(pres.charts.BAR, [{ name: "Same-video AUC", labels: MODS.map((m) => MOD_LABEL[m]), values: e1 }], darkChart({
    x: 0.6, y: 1.65, w: 7.9, h: 4.95, barDir: "col", chartColors: [H.accent1, H.lt2, H.lt2, H.lt2, H.lt2, H.lt2, H.accent1],
    valAxisMinVal: 0.5, valAxisMaxVal: 0.54, valAxisMajorUnit: 0.01, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    showTitle: true, title: "Are two viewers of the same video more alike? (axis starts at chance, 0.50)", showLegend: false,
  }));
  card(s, 8.9, 1.75, 3.8, 4.8);
  text(s, "SAME VIDEO vs DIFFERENT VIDEO", { x: 9.2, y: 1.95, w: 3.3, h: 0.3, fontSize: 10, bold: true, charSpacing: 2, color: MUTED });
  stat(s, 9.2, 2.35, 3.3, "0.50–0.53", "AUC across all signal types", BLUE, 44);
  text(s, "Two people watching the same video have barely more similar signals than two people watching different videos.",
    { x: 9.2, y: 3.9, w: 3.3, h: 1.3, fontSize: 14 });
  text(s, "195,525 pairs of viewers per signal. No model, no labels.", { x: 9.2, y: 5.4, w: 3.3, h: 0.8, fontSize: 12, italic: true, color: MUTED });
  notes(s, S2, "Now the real results. First, without any model, we compared the signals of two different people. If they " +
    "watch the same video, are their signals more alike than if they watch different videos? Only barely: between 0.50 and " +
    "0.53, where 0.50 means no link. EEG carries the most, skin and eyes almost nothing. So the physiology is not a simple " +
    "copy of the video.");

  // ================================================================ 8 E2
  s = content("Result 2 · Decoding transfers to new videos, but it is weak", "Results");
  const tg = ["rating_arousal", "rating_valence"];
  s.addChart(pres.charts.BAR, [
    { name: "Physiology · seen videos", labels: ["Arousal", "Valence"], values: tg.map((t) => pick(E23, t, "All").r_seen_videos) },
    { name: "Physiology · never-seen videos", labels: ["Arousal", "Valence"], values: tg.map((t) => pick(E23, t, "All").r_unseen_videos) },
    { name: "Just knowing the video", labels: ["Arousal", "Valence"], values: tg.map((t) => pick(E23, t, "All").r_video_mean_baseline) },
  ], darkChart({
    x: 0.6, y: 1.65, w: 7.9, h: 4.95, barDir: "col", chartColors: [H.accent1, H.accent2, "5A6496"], valAxisMinVal: 0,
    valAxisMaxVal: 1, valAxisMajorUnit: 0.25, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b",
    showTitle: true, title: "Prediction of ratings on new people (within-person r)",
  }));
  card(s, 8.9, 1.75, 3.8, 4.8);
  text(s, "VALENCE · ALL SIGNALS", { x: 9.2, y: 1.95, w: 3.3, h: 0.3, fontSize: 10, bold: true, charSpacing: 2, color: MUTED });
  stat(s, 9.2, 2.3, 1.6, r2(pick(E23, "rating_valence", "All").r_unseen_videos).toFixed(2), "physiology,\nnever-seen videos", ORANGE, 40);
  stat(s, 10.9, 2.3, 1.6, r2(pick(E23, "rating_valence", "All").r_video_mean_baseline).toFixed(2), "just knowing\nthe video", INK, 40);
  text(s, [{ text: "Seen ≈ never-seen: ", options: { bold: true, color: GREEN } }, { text: "not video recognition.", options: { breakLine: true } },
    { text: "But the video alone predicts far better than all the physiology together.", options: {} }],
  { x: 9.2, y: 4.0, w: 3.3, h: 1.7, fontSize: 14, paraSpaceAfter: 6 });
  text(s, "→ compare decoders to this baseline, not only to chance", { x: 9.2, y: 5.75, w: 3.3, h: 0.6, fontSize: 12, bold: true, color: AMBER });
  notes(s, S2, "Second result: can the signals predict the ratings? Yes, a little. For valence, which means how pleasant " +
    "the video felt, we get 0.18 using all signals on videos never seen in training, almost the same as on seen videos. " +
    "So the model is not just recognising videos. But look at the grey bars: simply knowing which video it was predicts " +
    "valence at 0.89. The video alone does far better than all the physiology together. Our message here: any emotion " +
    "decoder should be compared to this baseline, not only to chance.");

  // ================================================================ 9 E3
  s = content("Result 3 · The personal part is tiny, but real, in the EEG", "Results");
  const e3 = MODS.map((m) => pick(E23, "rating_valence", m));
  s.addChart(pres.charts.BAR, [{ name: "Person part, never-seen videos", labels: MODS.map((m) => MOD_LABEL[m] + (pick(E23, "rating_valence", m).q_dev_unseen < 0.05 ? " *" : "")),
    values: e3.map((r) => r.r_dev_unseen) }], darkChart({
    x: 0.6, y: 1.65, w: 7.1, h: 4.95, barDir: "col", chartColors: e3.map((r) => (r.q_dev_unseen < 0.05 ? H.accent2 : H.lt2)),
    valAxisMinVal: 0, valAxisMaxVal: 0.1, valAxisMajorUnit: 0.02, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    showTitle: true, title: "Predicting how a person differs from the crowd (valence)", showLegend: false,
  }));
  text(s, "* significant after Holm correction (1,000 permutations)", { x: 0.6, y: 6.6, w: 7, h: 0.3, fontSize: 11, italic: true, color: MUTED });
  card(s, 8.0, 1.75, 4.7, 4.8);
  const rE = pick(E23, "rating_valence", "EEG").r_dev_unseen;
  stat(s, 8.3, 1.95, 2.2, rE.toFixed(2), "EEG, on videos never\nseen in training", ORANGE, 48);
  s.addChart(pres.charts.DOUGHNUT, [{ name: "Variance", labels: ["explained", "not explained"], values: [rE * rE, 1 - rE * rE] }], {
    x: 10.55, y: 1.85, w: 1.95, h: 1.95, holeSize: 72, chartColors: [H.accent2, "2A3158"], showLegend: false, showValue: false,
    showPercent: false, showLabel: false, dataBorder: { pt: 0, color: H.dk2 },
  });
  text(s, "< 1%", { x: 10.55, y: 2.55, w: 1.95, h: 0.5, fontSize: 18, bold: true, align: "center", valign: "middle" });
  text(s, "of individual differences", { x: 10.4, y: 3.8, w: 2.25, h: 0.3, fontSize: 11, align: "center", color: MUTED });
  text(s, [{ text: "Real for a population, far from reading one person.", options: { bold: true, breakLine: true } },
    { text: "Heart, breathing and eyes carry nothing personal. EEG and all signals combined are the only ones that survive correction." , options: { color: "D6DAF0" } }],
  { x: 8.3, y: 4.35, w: 4.1, h: 2.0, fontSize: 14, paraSpaceAfter: 6 });
  notes(s, S2, "Third result, the one that answers our question. Can the signals predict the person part, meaning how " +
    "someone felt differently from everyone else? Mostly, no. Heart, breathing and eyes carry nothing personal. But the EEG " +
    "does, for pleasantness: 0.08 on never-seen videos, and it stays significant after correction. That is real, but it is " +
    "small: it explains less than one percent of the individual differences. Real at the level of a population, and very " +
    "far from reading one person's mind. [Speaker 3] will take it from here.");

  // ================================================================ 10 E4
  s = content("Result 4 · Reacting unlike the crowd ≠ feeling unlike the crowd", "Results");
  s.addChart(pres.charts.BAR, [
    { name: "Observed", labels: MODS.map((m) => MOD_LABEL[m]), values: MODS.map((m) => pick(E4, "rating_arousal", m).r_sync) },
    { name: "Expected by chance (null mean)", labels: MODS.map((m) => MOD_LABEL[m]), values: MODS.map((m) => pick(E4, "rating_arousal", m).null_mean) },
  ], darkChart({
    x: 0.6, y: 1.65, w: 7.9, h: 4.95, barDir: "col", chartColors: [H.accent5, "5A6496"], valAxisMinVal: -0.03,
    valAxisMaxVal: 0.04, valAxisMajorUnit: 0.01, showValue: false,
    showLegend: true, legendPos: "b", showTitle: true, title: "Distance from the crowd: body vs rating (arousal, within-person r)",
  }));
  card(s, 8.9, 1.75, 3.8, 4.8);
  iconDisc(s, I.users, 9.2, 1.95, 0.7, VIOLET);
  text(s, "OUR SYNCHRONY IDEA", { x: 10.05, y: 2.15, w: 2.5, h: 0.3, fontSize: 10, bold: true, charSpacing: 2, color: VIOLET });
  text(s, "Does someone whose body reacts unlike the other viewers also rate the video unlike them?", { x: 9.2, y: 2.85, w: 3.3, h: 1.1, fontSize: 14 });
  text(s, [{ text: "No: 0 of 14 tests survive correction.", options: { bold: true, breakLine: true } },
    { text: "Chance is not zero (grey bars): without the right null we would have reported a false effect.", options: { color: "D6DAF0" } }],
  { x: 9.2, y: 4.1, w: 3.3, h: 2.2, fontSize: 14, paraSpaceAfter: 6 });
  notes(s, S3, "Thanks. Our fourth result tests the idea we started with: synchrony. Does feeling like the crowd mean " +
    "reacting like the crowd? For each person, we measured how far their body's reaction was from the other viewers of the " +
    "same video, and how far their rating was from the others' ratings. The answer: they are not linked. No test survives " +
    "correction; there is only a weak trend for arousal in the EEG. And look at the grey bars: even by pure chance the score " +
    "is not zero. Without the right null test, we would have reported a false effect.");

  // ================================================================ 11 robustness
  s = content("The conclusion survives three stronger checks", "Results");
  const coh = ["cohort 1", "cohort 2", "cohort 4"].map((c) => ROB.find((r) => r.cohort === c && r.target === "rating_valence"));
  [[I.layers, "Nonlinear model", "Gradient-boosted trees rate slightly better (valence 0.21), but the personal part stays at 0.00–0.03."],
   [I.brain, "Riemannian EEG", "State-of-the-art covariance features do the same as, or worse than, simple band power."],
   [I.users, "Each cohort", "Valence on never-seen videos holds in each of the 3 large cohorts."]].forEach(([img, h, d], i) => {
    const y = 1.75 + i * 1.6;
    card(s, 0.6, y, 6.6, 1.4);
    iconDisc(s, I.check, 0.85, y + 0.33, 0.75, GREEN);
    text(s, h, { x: 1.85, y: y + 0.18, w: 5.2, h: 0.4, fontSize: 18, bold: true });
    text(s, d, { x: 1.85, y: y + 0.6, w: 5.2, h: 0.75, fontSize: 13, color: MUTED });
  });
  s.addChart(pres.charts.BAR, [{ name: "Valence, never-seen videos", labels: ["Cohort 1", "Cohort 2", "Cohort 4"],
    values: coh.map((r) => r.r_unseen_videos) }], darkChart({
    x: 7.6, y: 1.65, w: 5.1, h: 4.6, barDir: "col", chartColors: [H.accent3], valAxisMinVal: 0, valAxisMaxVal: 0.2,
    valAxisMajorUnit: 0.05, dataLabelPosition: "outEnd", showLegend: false, showTitle: true, title: "Valence, never-seen videos, by cohort",
  }));
  text(s, "A more powerful model does not uncover a hidden personal signal.", { x: 0.6, y: 6.5, w: 12.1, h: 0.4, fontSize: 15, bold: true, color: GREEN });
  notes(s, S3, "Maybe the personal signal is weak only because our model is too simple? We checked three ways. A nonlinear " +
    "model, gradient-boosted trees, predicts ratings slightly better, 0.21 for valence, but the personal part stays between " +
    "0 and 0.03. Advanced Riemannian EEG features do no better than simple band power. And the result holds in each of the " +
    "three large cohorts separately. A more powerful model does not find a hidden personal signal.");

  // ================================================================ 12 answer
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  tracker(s, "Results");
  text(s, "OUR ANSWER", { x: 0.6, y: 0.95, w: 6, h: 0.35, fontSize: 13, bold: true, charSpacing: 3, color: ORANGE });
  text(s, [{ text: "Mostly ", options: {} }, { text: "the kind of video", options: { color: BLUE } }, { text: ". A small, real part is ", options: {} },
    { text: "the person", options: { color: ORANGE } }, { text: ", and only the EEG shows it.", options: {} }],
  { x: 0.6, y: 1.35, w: 12.1, h: 1.6, fontSize: 36, bold: true, valign: "middle" });
  [[I.finger, "≈ 0.5", "no video fingerprint", BLUE], [I.film, "0.18", "decoding works on never-seen videos", BLUE],
   [I.scale, "0.89", "knowing the video beats physiology", INK], [I.brain, "0.08", "EEG reads a personal part of pleasantness", ORANGE],
   [I.users, "0 / 14", "reacting ≠ feeling unlike the crowd", VIOLET]].forEach(([img, n, l, col], i) => {
    const x = 0.6 + i * 2.45;
    card(s, x, 3.45, 2.25, 2.9);
    iconDisc(s, img, x + 0.25, 3.7, 0.65, LINE);
    text(s, n, { x: x + 0.25, y: 4.5, w: 1.9, h: 0.75, fontSize: 32, bold: true, color: col });
    text(s, l, { x: x + 0.25, y: 5.3, w: 1.85, h: 0.95, fontSize: 13, color: MUTED });
  });
  notes(s, S3, "So, our answer to the question. Brain and body signals mostly reflect the kind of video: what makes most " +
    "people find it pleasant or exciting. A small but real part reflects the individual, and only the EEG shows it.");

  // ================================================================ 13 data lessons
  pres.addSection({ title: "Lessons" });
  s = content("What took longer than expected: the data, not the models", "Lessons");
  [[I.clock, "Wrong day in one cohort", "In cohort 4 the label’s day did not match the recording: 43 sessions lost their trials until we matched by person + marker.", ORANGE],
   [I.warn, "Missing sensors", "8 recordings had no eye tracker and crashed our first full GPU run.", AMBER],
   [I.eye, "A clock of its own", "Gaze is stored at 166 Hz but runs at 166.358 Hz: 0.4 s drift in 3 minutes if read naively.", BLUE],
   [I.bug, "Blinks in disguise", "The tracker shows a blink as a sudden pupil shrink, not as missing data.", VIOLET]].forEach(([img, h, d, col], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.75 + Math.floor(i / 2) * 2.45;
    card(s, x, y, 5.95, 2.2);
    iconDisc(s, img, x + 0.3, y + 0.3, 0.75, col);
    text(s, h, { x: x + 1.3, y: y + 0.38, w: 4.4, h: 0.5, fontSize: 19, bold: true, color: col });
    text(s, d, { x: x + 1.3, y: y + 0.95, w: 4.4, h: 1.15, fontSize: 14, color: "D6DAF0" });
  });
  notes(s, S3, "What surprised us was that the hard part was not the AI. It was making the labels and the signals agree. In " +
    "one cohort, the day in the labels did not match the recordings, and we lost 43 sessions until we matched by person and " +
    "marker instead. Some recordings had no eye tracker and crashed our first run. [Your own sentence here, for example: " +
    "For me, the most confusing moment was...]");

  // ================================================================ 14 AI
  s = content("Working with AI: where it helped, where it did not", "Lessons");
  [[GREEN, I.robot, "Helped", ["Writing the extraction pipeline and analysis fast", "Proposing the simulated-data test that caught our statistical bug",
    "Debugging crashes from the GPU logs", "Drafting figures, README and paper"]],
   [ORANGE, I.warn, "Could not rely on it", ["Knowing how this dataset behaves: every assumption checked on real files",
    "Choosing the research question: that was ours", "Small factual slips (counts, labels) we had to verify"]]].forEach(([col, img, h, items], i) => {
    const x = 0.6 + i * 6.15;
    card(s, x, 1.75, 5.95, 3.55);
    iconDisc(s, img, x + 0.3, 1.95, 0.7, col);
    text(s, h, { x: x + 1.2, y: 2.05, w: 4.4, h: 0.5, fontSize: 21, bold: true, color: col });
    text(s, items.map((t, k) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: k < items.length - 1 } })),
      { x: x + 0.35, y: 2.85, w: 5.3, h: 2.35, fontSize: 15, paraSpaceAfter: 8, color: "D6DAF0" });
  });
  card(s, 0.6, 5.55, 12.1, 1.1, "3A2418");
  iconDisc(s, I.bulb, 0.85, 5.72, 0.75, AMBER);
  text(s, [{ text: "Biggest learning: ", options: { color: AMBER } }, { text: "how you evaluate a model matters more than the model." }],
    { x: 1.85, y: 5.6, w: 10.6, h: 1.0, fontSize: 21, bold: true, valign: "middle" });
  notes(s, S3, "We used AI tools throughout. They helped us write the pipeline quickly, debug crashes from the GPU logs, " +
    "and they suggested the simulated-data test that caught our statistical mistake. But they could not know how this " +
    "dataset really behaves: every assumption had to be checked on real files, and the research question was ours. " +
    "[Your own sentence here.] Our biggest learning: how you evaluate a model matters more than the model itself.");

  // ================================================================ 15 next steps
  s = content("With four more weeks", "Lessons");
  s.addShape(pres.shapes.LINE, { x: 1.2, y: 2.55, w: 10.9, h: 0, line: { color: LINE, width: 3 } });
  [[I.clock, "Time", "Longer windows and response delays, so skin and heart have time to react"],
   [I.users, "People", "Who is well decoded? Is the personal signal concentrated in some viewers?"],
   [I.brain, "Raw signals", "A deep model on raw EEG, judged with the same seen / never-seen test"],
   [I.id, "Same person, two IDs", "Ask HABS for the cross-cohort ID mapping to rule out any leakage"]].forEach(([img, h, d], i) => {
    const x = 0.6 + i * 3.1;
    card(s, x - 0.15, 3.15, 2.95, 2.75);
    iconDisc(s, img, x + 0.6, 2.0, 1.1, [BLUE, ORANGE, GREEN, VIOLET][i]);
    text(s, String(i + 1).padStart(2, "0"), { x: x + 0.1, y: 3.35, w: 2.9, h: 0.5, fontSize: 14, bold: true, charSpacing: 2, color: MUTED });
    text(s, h, { x: x + 0.1, y: 3.8, w: 2.6, h: 0.5, fontSize: 20, bold: true });
    text(s, d, { x: x + 0.1, y: 4.35, w: 2.55, h: 1.4, fontSize: 14, color: MUTED });
  });
  notes(s, S3, "With four more weeks, we would use longer time windows, because skin and heart react slowly; find out " +
    "whether the personal signal is concentrated in some people; try a deep model on raw EEG, judged with the same strict " +
    "test; and remove any possible leakage from people who appear under two IDs.");

  // ================================================================ 16 thanks
  s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Lessons" });
  s.addImage({ data: WAVE, x: 0, y: 5.6, w: 13.33, h: 1.9, transparency: 55, sizing: { type: "cover", w: 13.33, h: 1.9 } });
  s.addText("Thank you", { placeholder: "title" });
  s.addText("Code, figures and paper: github.com/HazourliTasnim/habs-totally-spies\nTeam Totally Spies", { placeholder: "body" });
  card(s, 9.4, 1.6, 3.2, 3.6, "FFFFFF");
  s.addImage({ data: QR, x: 9.6, y: 1.8, w: 2.8, h: 2.8 });
  text(s, "scan for the code", { x: 9.4, y: 4.7, w: 3.2, h: 0.35, fontSize: 12, bold: true, align: "center", color: BG });
  notes(s, S3, "Everything we showed is reproducible from our GitHub repository. Thank you for listening!");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log(OUT);
}
main().catch((e) => { console.error(e); process.exit(1); });
