"use strict";

const W = 1000, H = 640;
const CAMERA_RETRY = 800, CAMERA_TIMEOUT = 12000;
const BASELINE_TIME = 1000, BASELINE_MIN_FRAMES = 8;
const HOLD_TIME = 2000, MAX_FRAME_GAP = 250;
const SMOOTH_FRAMES = 3, RESULT_TIME = 1500;
const TASKS = ["smile", "sad", "surprise"];
const MESH_ROOT =
  "https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619";
const MODEL_URL = "./vosk-model-small-ja-0.22.tar.gz";

const C = {
  bg: "#ffe4ef", panel: "#fff8fb", pink: "#f8a6c6",
  ink: "#65304c", muted: "#89536e", accent: "#bf417b",
  white: "#fff", green: "#258251", red: "#b9172d",
  redFill: "#ffe0e6", video: "#422d39"
};
const COLORS = ["#f65597", "#4fbde5", "#ffca41", "#5ecd8f", "#ac7ef2"];

const stage = document.getElementById("stage");
const canvas = document.getElementById("screen");
const ctx = canvas.getContext("2d");
const video = document.getElementById("camera");
const action = document.getElementById("action");
const announcement = document.getElementById("announcement");

let state = "title", order = [], index = 0, generation = 0;
let mesh = null, modelPromise = null, model = null;
let camera = null, mic = null, audio = null;
let micSource = null, micNode = null, silent = null;
let recognizers = [], listenFrame = null;
let notesPlaying = [];
let errorLines = [], particles = [], resultAt = 0;
let baseline = null, neutralSamples = [], neutralStart = null;
let previousFrameAt = null, recent = [], raw = null;
let holdStart = null, held = 0, needRelease = false;
let cameraPending = null, nextOpenAt = 0, lossSince = null;
let videoTime = -1, videoSeenAt = -Infinity, lastAnalyzed = -1;
let analyzing = false;

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const rand = (lo, hi) => lo + Math.random() * (hi - lo);

function shuffledTasks() {
  const a = [...TASKS];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function faceMetrics(points, width, height) {
  const pixel = i => [points[i].x * width, points[i].y * height];
  const [ax, ay] = pixel(33);
  const [bx, by] = pixel(263);
  const dx = bx - ax, dy = by - ay;
  const scale = Math.hypot(dx, dy);
  if (scale < 25) return null;
  const ux = dx / scale, uy = dy / scale;

  function xy(i) {
    const [px, py] = pixel(i);
    const x = px - ax, y = py - ay;
    return [(x * ux + y * uy) / scale, (-x * uy + y * ux) / scale];
  }

  const y = i => xy(i)[1];
  function eye(a, b, c, d, e, f) {
    const span = Math.max(Math.abs(xy(a)[0] - xy(b)[0]), .01);
    return (Math.abs(y(c) - y(d)) + Math.abs(y(e) - y(f))) / (2 * span);
  }

  const left = eye(33, 133, 160, 144, 158, 153);
  const right = eye(362, 263, 385, 380, 387, 373);
  const brow = ((y(33) + y(133)) / 2 - y(105)
              + (y(362) + y(263)) / 2 - y(334)) / 2;
  const nose = y(2);
  return [nose - y(61), nose - y(291),
    Math.abs(xy(291)[0] - xy(61)[0]), left, right, brow];
}

function medianMetrics(rows) {
  return rows[0].map((_, column) => {
    const values = rows.map(row => row[column]).sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    return values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
  });
}

function faceMatches(task, current, base) {
  const [cl, cr, width, left, right, brow] = current;
  const [bcl, bcr, bwidth, bleft, bright, bbrow] = base;

  if (task === "smile") {
    const lift = (cl - bcl + cr - bcr) / 2;
    const wider = width / Math.max(bwidth, .01);
    return (lift >= .015 && wider >= 1.03) ||
           (lift >= .005 && wider >= 1.10);
  }

  const lr = left / Math.max(bleft, .01);
  const rr = right / Math.max(bright, .01);
  const average = (lr + rr) / 2;

  if (task === "sad") {
    return Math.min(lr, rr) >= .24 && average <= .83 && Math.max(lr, rr) <= .93;
  }
  if (task === "surprise") {
    return (average >= 1.14 && Math.min(lr, rr) >= 1.02) ||
           (brow - bbrow >= .017 && Math.min(lr, rr) >= .80);
  }
  return false;
}

function isHaa(text) {
  const normalized = text.normalize("NFKC")
    .replace(/[ァ-ヶ]/g, c => String.fromCharCode(c.charCodeAt(0) - 0x60))
    .replace(/[\s、。！？!?・]+/g, "")
    .replace(/[ぁー〜~]/g, "あ")
    .replace(/っ+$/, "");
  return /^はあ+$/u.test(normalized);
}

function setState(next, message = "") {
  state = next;
  const labels = {
    title: "スタート",
    error: "もういちど ためす",
    done: "スタートにもどる"
  };
  action.hidden = !labels[next];
  if (labels[next]) action.textContent = labels[next];
  announcement.textContent = message;
}

function stopStream(stream) {
  stream?.getTracks().forEach(track => track.stop());
}

function closeCamera() {
  stopStream(camera);
  camera = null;
  cameraPending = null;
  video.srcObject = null;
  videoTime = lastAnalyzed = -1;
  videoSeenAt = -Infinity;
  stage.classList.remove("has-camera");
}

function clearRecognizers() {
  listenFrame = null;
  const old = recognizers;
  recognizers = [];
  for (const recognizer of old) {
    try { recognizer.remove(); } catch (err) { console.warn(err); }
  }
}

function resetAttempt() {
  holdStart = null;
  held = 0;
  clearRecognizers();
}

function closeDevices() {
  closeCamera();
  clearRecognizers();
  stopStream(mic);
  mic = null;
  if (micNode) micNode.port.onmessage = null;
  for (const node of [micSource, micNode, silent]) node?.disconnect();
  micSource = micNode = silent = null;
  const oldMesh = mesh;
  mesh = null;
  if (oldMesh) Promise.resolve().then(() => oldMesh.close()).catch(console.warn);
}

function showError(...lines) {
  generation++;
  closeDevices();
  resetAttempt();
  errorLines = lines;
  setState("error", lines.join(" "));
}

async function openCamera(token) {
  if (token !== generation || cameraPending || camera) return;
  const attempt = {};
  cameraPending = attempt;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: "user" },
        width: { ideal: 640 },
        height: { ideal: 480 }
      }
    });
    if (token !== generation || cameraPending !== attempt) {
      stopStream(stream);
      return;
    }
    camera = stream;
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    if (token === generation && cameraPending === attempt) {
      console.warn("カメラ:", err);
      closeCamera();
    }
  } finally {
    if (cameraPending === attempt) cameraPending = null;
    if (token === generation) nextOpenAt = performance.now() + CAMERA_RETRY;
  }
}

// 別ファイルを増やさず、マイクのサンプルを取得した位置を
// AudioContextのサンプル番号で記録する。
const workletCode = `
  class GameMicrophone extends AudioWorkletProcessor {
    constructor() {
      super();
      this.block = new Float32Array(Math.max(1, Math.round(sampleRate * .025)));
      this.used = 0;
      this.first = 0;
    }
    process(inputs) {
      const channel = inputs[0]?.[0];
      if (!channel) {
        this.used = 0;
        return true;
      }
      for (let i = 0; i < channel.length; i++) {
        if (!this.used) this.first = currentFrame + i;
        this.block[this.used++] = channel[i];
        if (this.used === this.block.length) {
          this.port.postMessage(
            { first: this.first, pcm: this.block }, [this.block.buffer]
          );
          this.block = new Float32Array(this.used);
          this.used = 0;
        }
      }
      return true;
    }
  }
  registerProcessor("game-microphone", GameMicrophone);
`;

async function setupMicrophone(token) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: false, audio: { channelCount: { ideal: 1 } }
  });
  if (token !== generation) {
    stopStream(stream);
    return;
  }
  mic = stream;

  if (!setupMicrophone.moduleLoaded) {
    const url = URL.createObjectURL(
      new Blob([workletCode], { type: "text/javascript" })
    );
    try {
      await audio.audioWorklet.addModule(url);
      setupMicrophone.moduleLoaded = true;
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  if (token !== generation) return;

  micSource = audio.createMediaStreamSource(stream);
  micNode = new AudioWorkletNode(audio, "game-microphone");
  silent = audio.createGain();
  silent.gain.value = 0;
  micNode.port.onmessage = ({ data }) => {
    if (token === generation) acceptAudio(data);
  };
  micSource.connect(micNode).connect(silent).connect(audio.destination);
}

function newRecognizers() {
  const normal = new model.KaldiRecognizer(audio.sampleRate);
  const list = [normal];

  try {
    const candidates = [
      "はあ", "はぁ", "はー", "はあっ", "ハア", "ハァ", "ハー", "は あ"
    ];
    list.push(new model.KaldiRecognizer(
      audio.sampleRate, JSON.stringify([...candidates, "[unk]"])
    ));
  } catch (err) {
    console.warn("限定語彙を使えないため通常認識で続行:", err);
  }

  for (const recognizer of list) {
    recognizer.on("result", message => {
      if (state !== "red" || listenFrame === null ||
          !recognizers.includes(recognizer)) return;

      const heard = message.result?.text ?? "";
      if (heard) console.debug("音声認識:", heard);
      if (isHaa(heard)) correct();
    });
  }
  return list;
}

function acceptAudio({ first, pcm }) {
  if (state !== "red" || listenFrame === null) return;

  const skip = Math.max(0, listenFrame - first);
  if (skip >= pcm.length) return;

  try {
    const clip = pcm.subarray(skip);
    const buffer = audio.createBuffer(1, clip.length, audio.sampleRate);
    buffer.copyToChannel(clip, 0);
    for (const recognizer of recognizers) recognizer.acceptWaveform(buffer);
  } catch (err) {
    console.error(err);
    showError("音声を確認できませんでした",
              "音声モデルとマイクを確認してください。");
  }
}

function playNotes(notes) {
  if (!audio || audio.state !== "running") return;
  const rate = audio.sampleRate;
  const length = notes.reduce((sum, [, sec]) => sum + Math.round(rate * sec), 0);
  const buffer = audio.createBuffer(1, length, rate);
  const samples = buffer.getChannelData(0);
  let offset = 0;
  for (const [hz, sec] of notes) {
    const count = Math.round(rate * sec);
    for (let i = 0; i < count; i++) {
      const envelope = Math.min(1, i / (rate * .01)) * (1 - i / count) ** 1.5;
      samples[offset++] = (6200 / 32768) * envelope *
        Math.sin(2 * Math.PI * hz * i / rate);
    }
  }
  const source = audio.createBufferSource();
  source.buffer = buffer;
  source.connect(audio.destination);
  notesPlaying.push(source);
  source.onended = () => {
    source.disconnect();
    notesPlaying = notesPlaying.filter(item => item !== source);
  };
  source.start();
}

function stopNotes() {
  for (const source of notesPlaying) {
    try { source.stop(); } catch (_) {}
  }
  notesPlaying = [];
}

function confetti(count) {
  return Array.from({ length: count }, () => [
    rand(20, W - 20), rand(-250, 0), rand(-75, 75), rand(130, 350),
    COLORS[Math.floor(Math.random() * COLORS.length)]
  ]);
}

function correct() {
  clearRecognizers();
  resultAt = performance.now();
  particles = confetti(120);
  setState("correct", "ピンポン！ せいかい！");
  playNotes([[659, .12], [880, .14], [1047, .32]]);
}

function faceFrame(metrics, now) {
  const fresh = previousFrameAt !== null &&
    now - previousFrameAt <= MAX_FRAME_GAP;
  previousFrameAt = metrics ? now : null;
  raw = metrics;

  if (state === "baseline") {
    if (!raw || !fresh) {
      neutralSamples = [];
      neutralStart = null;
    }
    if (raw) {
      neutralStart ??= now;
      neutralSamples.push(raw);
      if (now - neutralStart >= BASELINE_TIME &&
          neutralSamples.length >= BASELINE_MIN_FRAMES) {
        baseline = medianMetrics(neutralSamples);
        neutralSamples = [];
        recent = [];
        needRelease = true;
        setState("play", `おだい ${index + 1} / ${order.length}`);
      }
    }
    return;
  }

  if (state !== "play") return;
  if (!raw || !fresh) {
    recent = [];
    resetAttempt();
  }
  if (!raw) return;

  recent.push(raw);
  if (recent.length > SMOOTH_FRAMES) recent.shift();
  const match = faceMatches(order[index], medianMetrics(recent), baseline);

  if (needRelease) {
    if (!match) needRelease = false;
    return;
  }
  if (!match) {
    resetAttempt();
    return;
  }

  holdStart ??= now;
  held = Math.min(HOLD_TIME, now - holdStart);
  if (held < HOLD_TIME) return;

  try {
    recognizers = newRecognizers();
    setState("red", "いま！「はあ」と いってね。かおは ゆるめて OK");
  } catch (err) {
    console.error(err);
    showError("音声認識を開始できません",
              "音声モデルとマイクを確認してください。");
  }
}

function updateCamera(now) {
  const checkingFace = state === "baseline" || state === "play";
  if (!camera && !cameraPending && now >= nextOpenAt) {
    void openCamera(generation);
  }

  if (camera && video.readyState >= 2 && video.currentTime !== videoTime) {
    videoTime = video.currentTime;
    videoSeenAt = now;
  }

  const visible = !!camera && !video.paused &&
    video.readyState >= 2 && now - videoSeenAt <= MAX_FRAME_GAP;
  stage.classList.toggle("has-camera", visible);

  if (!visible) {
    lossSince ??= now;
    if (checkingFace) faceFrame(null, now);

    if (checkingFace && now - lossSince >= CAMERA_TIMEOUT) {
      showError("カメラ映像を取得できません",
                "カメラの許可や、ほかのアプリの使用状況を確認してください。");
    } else if (camera && now - lossSince >= CAMERA_RETRY) {
      closeCamera();
      nextOpenAt = now + 150;
    }
    return;
  }

  lossSince = null;
  if (!checkingFace || !mesh || analyzing || videoTime === lastAnalyzed) return;

  const token = generation;
  const engine = mesh;
  analyzing = true;
  lastAnalyzed = videoTime;
  Promise.resolve().then(() => engine.send({ image: video })).catch(err => {
    if (token !== generation) return;
    console.error(err);
    showError("表情を確認できませんでした", "MediaPipe を確認してください。");
  }).finally(() => {
    if (token === generation) analyzing = false;
  });
}

async function startRound() {
  const token = ++generation;
  closeDevices();
  resetAttempt();
  order = shuffledTasks();
  index = 0;
  baseline = null;
  neutralSamples = [];
  recent = [];
  neutralStart = previousFrameAt = lossSince = null;
  raw = null;
  nextOpenAt = 0;
  needRelease = analyzing = false;
  setState("prepare", "カメラとマイクを じゅんび中");

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("カメラとマイクを使うにはHTTPSが必要です。");
    }
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    audio ??= new AudioContextClass();
    // Safariの自動再生制限に対応：スタートのタップ内で有効化。
    const audioReady = audio.resume();

    // 最初のお題を先に描画してから機器とモデルを準備する。
    draw(performance.now());
    await new Promise(resolve =>
      requestAnimationFrame(() => requestAnimationFrame(resolve))
    );
    await audioReady;
    if (token !== generation) return;

    mesh = new FaceMesh({ locateFile: file => `${MESH_ROOT}/${file}` });
    mesh.setOptions({
      maxNumFaces: 1,
      minDetectionConfidence: .55,
      minTrackingConfidence: .55
    });
    mesh.onResults(results => {
      if (token !== generation || !["baseline", "play"].includes(state)) return;
      const points = results.multiFaceLandmarks?.[0];
      faceFrame(points ? faceMetrics(points, video.videoWidth, video.videoHeight) : null,
                performance.now());
    });

    modelPromise ??= Vosk.createModel(MODEL_URL).catch(err => {
      modelPromise = null;
      throw err;
    });
    const [loadedModel] = await Promise.all([modelPromise, setupMicrophone(token)]);
    if (token !== generation) return;
    model = loadedModel;
    setState("baseline", "まずは ふつうの かおで カメラを みてね");
  } catch (err) {
    if (token !== generation) return;
    console.error(err);
    showError("ゲームの準備ができませんでした",
              "音声モデル・マイクの許可・MediaPipe を確認してください。");
  }
}

// 描画：元の1000×640座標で配置し、文字の大きさは短い方の画面倍率に合わせる。
let sx = 1, sy = 1, fontScale = 1;

function box(x, y, w, h, color, radius = 0, line = 0) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, radius);
  if (line) {
    ctx.strokeStyle = color;
    ctx.lineWidth = line;
    ctx.stroke();
  } else {
    ctx.fillStyle = color;
    ctx.fill();
  }
}

function ellipse(x, y, rx, ry, color, line = 0) {
  ctx.beginPath();
  ctx.ellipse(x, y, rx, ry, 0, 0, 2 * Math.PI);
  if (line) {
    ctx.strokeStyle = color;
    ctx.lineWidth = line;
    ctx.stroke();
  } else {
    ctx.fillStyle = color;
    ctx.fill();
  }
}

function font(size) {
  ctx.font = `${size * fontScale}px "Hiragino Sans", sans-serif`;
}

function text(label, size, x, y, color = C.ink) {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  font(size);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = color;
  ctx.fillText(label, x * sx, y * sy);
  ctx.restore();
}

function ruby(parts, size, x, y, small = 14) {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const widths = parts.map(([word, reading]) => {
    font(size);
    const body = ctx.measureText(word).width;
    font(small);
    return Math.max(body, reading ? ctx.measureText(reading).width : 0);
  });
  let left = x * sx - widths.reduce((a, b) => a + b, 0) / 2;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  parts.forEach(([word, reading], i) => {
    const mid = left + widths[i] / 2;
    font(size);
    ctx.fillStyle = C.ink;
    ctx.fillText(word, mid, y * sy);
    if (reading) {
      font(small);
      ctx.fillStyle = C.muted;
      ctx.fillText(reading, mid, y * sy - (size / 2 + small / 2 + 1) * fontScale);
    }
    left += widths[i];
  });
  ctx.restore();
}

function smilingFace(x, y) {
  ellipse(x, y + 7, 76, 76, C.pink);
  ellipse(x, y, 76, 76, "#fff1bf");
  ellipse(x, y, 76, 76, C.ink, 3);
  for (const dx of [-27, 27]) {
    ctx.beginPath();
    ctx.ellipse(x + dx, y - 15, 12, 11, 0, Math.PI, 2 * Math.PI);
    ctx.strokeStyle = C.ink;
    ctx.lineWidth = 4;
    ctx.stroke();
  }
  for (const dx of [-45, 45]) ellipse(x + dx, y + 9.5, 12, 6.5, C.pink);
  ctx.beginPath();
  ctx.moveTo(x - 29, y + 13);
  for (const [dx, dy] of [[29, 13], [21, 33], [0, 43], [-21, 33]]) {
    ctx.lineTo(x + dx, y + dy);
  }
  ctx.closePath();
  ctx.fillStyle = C.ink;
  ctx.fill();
  ellipse(x, y + 34.5, 12, 4.5, C.pink);
}

function drawTask(task, red) {
  if (task === "smile") {
    ruby([["すごく", ""], ["笑顔", "えがお"], ["で", ""]], 32, 220, 169);
    ruby([["口", "くち"], ["の はしを ", ""], ["上", "あ"], ["げてね", ""]],
         25, 220, 384);
  } else if (task === "sad") {
    ruby([["かなしい", ""], ["顔", "かお"], ["で", ""]], 32, 220, 169);
    ruby([["目", "め"], ["を ", ""], ["細", "ほそ"], ["めてね", ""]],
         28, 220, 384);
  } else {
    text("たいへん びっくり！", 31, 220, 169);
    ruby([["目", "め"], ["を すこし ", ""], ["大", "おお"], ["きく", ""]],
         23, 220, 371);
    ruby([["または まゆげを ", ""], ["上", "あ"], ["げてね", ""]],
         23, 220, 413);
  }
  box(55, 206, 330, 124, red ? C.redFill : C.white, 24);
  box(55, 206, 330, 124, red ? C.red : C.accent, 24, red ? 6 : 3);
  text("はあ", 83, 220, 268, red ? C.red : C.ink);
}

function drawConfetti(now) {
  const t = (now - resultAt) / 1000;
  for (const [x, y, vx, vy, color] of particles) {
    const px = x + vx * t, py = y + vy * t + 50 * t ** 2;
    if (px > -12 && px < W && py > -12 && py < H) {
      box(px, py, 9, 12, color, 2);
    }
  }
}

function draw(now) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(stage.clientWidth * dpr));
  const height = Math.max(1, Math.round(stage.clientHeight * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  sx = width / W;
  sy = height / H;
  fontScale = Math.min(sx, sy);
  ctx.setTransform(sx, 0, 0, sy, 0, 0);
  box(0, 0, W, H, C.bg);

  if (state === "title") {
    ruby([["はあって", ""], ["言", "い"], ["うゲーム", ""]], 58, 500, 125, 20);
    smilingFace(205, 307);
    text("おだいの かおを 2びょう キープ！", 25, 615, 252);
    text("赤くなったら「はあ」と いおう", 25, 615, 314);
    text("赤くなったら かおを ゆるめて OK", 22, 615, 375, C.muted);
    if (stage.requestFullscreen) {
      text("F11 / F：全画面の切り替え", 18, 500, 595, C.muted);
    }
    return;
  }

  if (state === "error") {
    text("じゅんびを かくにんしてね", 36, 500, 150);
    errorLines.forEach((line, i) => text(line, 22, 500, 263 + i * 50, C.muted));
    return;
  }

  if (state === "done") {
    drawConfetti(now);
    box(128, 108, 744, 330, C.panel, 38);
    box(128, 108, 744, 330, C.pink, 38, 4);
    text(`${order.length} / ${order.length} CLEAR!`, 31, 500, 167, C.accent);
    ruby([["全問正解", "ぜんもんせいかい"], ["！", ""]], 62, 500, 269, 20);
    text("おめでとう！", 51, 500, 366);
    return;
  }

  text("はあって言うゲーム", 32, 500, 42);
  box(20, 82, 400, 538, C.panel, 26);
  if (stage.classList.contains("has-camera")) {
    ctx.clearRect(435, 82, 545, 538);
  } else {
    box(435, 82, 545, 538, C.video);
    text("カメラ映像を まっています", 24, 707.5, 351, C.white);
  }
  box(435, 82, 545, 538, C.pink, 0, 2);
  text(`おだい ${index + 1} / ${order.length}`, 23, 220, 114, C.muted);
  drawTask(order[index], state === "red");

  const full = state === "red" || state === "correct";
  const progress = full ? 324 : Math.floor(clamp(324 * held / HOLD_TIME, 0, 323));
  box(58, 445, 324, 24, "#f3d4e2", 12);
  if (progress) box(58, 445, progress, 24, full ? C.green : C.accent, 12);

  if (state === "correct") {
    drawConfetti(now);
    text("ピンポン！ せいかい！", 29, 220, 533, C.green);
  } else if (state === "red") {
    text("いま！「はあ」と いってね", 25, 220, 513, C.red);
    text("かおは ゆるめて OK", 21, 220, 553, C.muted);
  } else if (state === "prepare") {
    text("カメラとマイクを じゅんび中", 21, 220, 530, C.muted);
  } else if (lossSince !== null) {
    text("カメラを つなぎなおしています", 20, 220, 530, C.muted);
  } else if (state === "baseline") {
    text("まずは ふつうの かおで", 24, 220, 512);
    text("カメラを みてね", 21, 220, 551, C.muted);
  } else if (!raw) {
    text("かおを カメラに むけてね", 23, 220, 530, C.muted);
  } else if (needRelease) {
    text("いちど ふつうの かおに もどそう", 21, 220, 530, C.muted);
  } else if (holdStart !== null) {
    text("そのかおを キープ！", 24, 220, 530, C.accent);
  } else {
    text("おだいの かおを つくろう", 23, 220, 530);
  }
}

function tick(now) {
  if (["baseline", "play", "red", "correct"].includes(state)) updateCamera(now);

  if (state === "correct" && now - resultAt >= RESULT_TIME) {
    index++;
    resetAttempt();
    recent = [];
    previousFrameAt = null;
    raw = null;
    needRelease = true;

    if (index === order.length) {
      closeDevices();
      resultAt = now;
      particles = confetti(280);
      setState("done", "全問正解！ おめでとう！");
      playNotes([[523, .14], [659, .14], [784, .14], [1047, .55]]);
    } else {
      setState("play", `おだい ${index + 1} / ${order.length}`);
    }
  }

  draw(now);

  if (state === "red" && listenFrame === null) {
    // この描画の次のフレームから受け付ける。赤になる前の音は不採用。
    const token = generation;
    requestAnimationFrame(() => {
      if (token === generation && state === "red" && listenFrame === null) {
        listenFrame = Math.ceil(audio.currentTime * audio.sampleRate);
      }
    });
  }
  requestAnimationFrame(tick);
}

action.addEventListener("click", () => {
  if (state === "done") {
    stopNotes();
    setState("title");
  } else if (state === "title" || state === "error") {
    void startRound();
  }
});

window.addEventListener("keydown", event => {
  if (!["F11", "f", "F"].includes(event.key) || !stage.requestFullscreen) return;
  event.preventDefault();
  const change = document.fullscreenElement
    ? document.exitFullscreen()
    : stage.requestFullscreen();
  change.catch(console.warn);
});

window.addEventListener("pagehide", () => {
  generation++;
  closeDevices();
  stopNotes();
  setState("title");
});

requestAnimationFrame(tick);
