import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

// Загружаем публичную ONNX-модель напрямую с Hugging Face.
// Это убирает зависимость от отдельного Cloudflare Worker при смене модели.
env.remoteHost = "https://huggingface.co/";
env.remotePathTemplate = "{model}/resolve/{revision}/";

// В Transformers.js 3.8.1 исправляем буквальный сегмент {file}, если он попал в URL.
const nativeFetch = globalThis.fetch.bind(globalThis);
env.fetch = (input, init) => {
  if (input instanceof Request) {
    const fixedRequest = new Request(input.url.replace(/\/\{file\}\//g, "/"), input);
    return nativeFetch(fixedRequest, init);
  }
  return nativeFetch(String(input).replace(/\/\{file\}\//g, "/"), init);
};

const input = document.getElementById("audioFile");
const info = document.getElementById("fileInfo");
const action = document.getElementById("transcribeBtn");
const card = document.querySelector(".upload-card");
const dialog = document.getElementById("loginDialog");
const resultPanel = document.getElementById("resultPanel");
const resultText = document.getElementById("resultText");
const copyBtn = document.getElementById("copyBtn");
const downloadBtn = document.getElementById("downloadBtn");
let selected = null;
let transcriberPromise = null;
let busy = false;

function choose(file) {
  if (!file) return;
  if (!file.type.startsWith("audio/") && !/\.(mp3|wav|m4a|ogg|aac|flac|webm)$/i.test(file.name)) {
    info.textContent = "Пожалуйста, выберите аудиофайл.";
    selected = null;
    action.disabled = true;
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    info.textContent = "Файл больше лимита 20 МБ. Пока выберите файл поменьше.";
    selected = null;
    action.disabled = true;
    return;
  }
  selected = file;
  resultPanel.hidden = true;
  info.textContent = "Выбран файл: " + file.name + " · " + (file.size / 1024 / 1024).toFixed(1) + " МБ";
  action.disabled = false;
}

input.addEventListener("change", e => choose(e.target.files[0]));
card.addEventListener("dragover", e => { e.preventDefault(); card.classList.add("dragging"); });
card.addEventListener("dragleave", () => card.classList.remove("dragging"));
card.addEventListener("drop", e => {
  e.preventDefault();
  card.classList.remove("dragging");
  choose(e.dataTransfer.files[0]);
});

function setStatus(message) {
  info.textContent = message;
}

async function loadTranscriber() {
  if (transcriberPromise) return transcriberPromise;
  transcriberPromise = (async () => {
    setStatus("Загружаем модель распознавания. При первом запуске это может занять несколько минут…");
    const progress_callback = (event) => {
      if (event.status === "progress" && event.total) {
        const percent = Math.round(event.progress || 0);
        setStatus("Загрузка модели распознавания: " + percent + "%");
      } else if (event.status === "ready") {
        setStatus("Модель готова. Подготавливаем аудио…");
      }
    };
    if (navigator.gpu) {
      try {
        return await pipeline("automatic-speech-recognition", "onnx-community/whisper-base", {
          device: "webgpu",
          dtype: "fp16",
          progress_callback
        });
      } catch (gpuError) {
        console.warn("WebGPU недоступен, используем процессор:", gpuError);
      }
    }
    return await pipeline("automatic-speech-recognition", "onnx-community/whisper-base", {
      dtype: "q8",
      progress_callback
    });
  })().catch(error => {
    transcriberPromise = null;
    throw error;
  });
  return transcriberPromise;
}

async function decodeAudio(file) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  const OfflineContextClass = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!AudioContextClass) throw new Error("Браузер не поддерживает обработку аудио.");

  const context = new AudioContextClass();
  try {
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    const targetRate = 16000;

    // Сначала аккуратно сводим стерео в моно.
    const monoBuffer = context.createBuffer(1, decoded.length, decoded.sampleRate);
    const monoChannel = monoBuffer.getChannelData(0);
    for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
      const data = decoded.getChannelData(channel);
      for (let i = 0; i < data.length; i++) monoChannel[i] += data[i] / decoded.numberOfChannels;
    }

    // Используем качественный ресемплинг браузера вместо простой линейной интерполяции.
    if (OfflineContextClass) {
      const outputLength = Math.ceil(decoded.duration * targetRate);
      const offline = new OfflineContextClass(1, outputLength, targetRate);
      const source = offline.createBufferSource();
      source.buffer = monoBuffer;
      source.connect(offline.destination);
      source.start(0);
      const rendered = await offline.startRendering();
      return new Float32Array(rendered.getChannelData(0));
    }

    // Резервный путь для старых браузеров.
    const length = Math.ceil(decoded.duration * targetRate);
    const output = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      const position = i * decoded.sampleRate / targetRate;
      const left = Math.floor(position);
      const right = Math.min(left + 1, decoded.length - 1);
      const fraction = position - left;
      output[i] = monoChannel[left] * (1 - fraction) + monoChannel[right] * fraction;
    }
    return output;
  } finally {
    await context.close();
  }
}

action.addEventListener("click", async () => {
  if (!selected || busy) return;
  busy = true;
  action.disabled = true;
  action.textContent = "Идёт распознавание…";
  resultPanel.hidden = true;
  try {
    const model = await loadTranscriber();
    setStatus("Читаем аудиофайл…");
    const audio = await decodeAudio(selected);
    setStatus("Распознаём речь. Не закрывайте эту страницу…");
    const languageValue = document.getElementById("language").value;
    const options = { chunk_length_s: 30, stride_length_s: 3, task: "transcribe" };
    if (languageValue !== "auto") {
      const languageMap = {
        "Русский": "russian",
        "Английский": "english",
        "Украинский": "ukrainian",
        "Казахский": "kazakh"
      };
      if (languageMap[languageValue]) options.language = languageMap[languageValue];
    }
    const output = await model(audio, options);
    const text = (output.text || "").trim();
    if (!text) throw new Error("Не удалось распознать речь. Попробуйте запись с более чётким звуком.");
    resultText.value = text;
    resultPanel.hidden = false;
    setStatus("Готово! Расшифровка выполнена на вашем устройстве.");
    resultPanel.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    console.error(error);
    setStatus("Не получилось обработать аудио: " + (error.message || "неизвестная ошибка"));
  } finally {
    busy = false;
    action.disabled = !selected;
    action.textContent = "Расшифровать аудио";
  }
});

copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(resultText.value);
    copyBtn.textContent = "Скопировано!";
    setTimeout(() => copyBtn.textContent = "Копировать текст", 1800);
  } catch {
    resultText.select();
    document.execCommand("copy");
    copyBtn.textContent = "Скопировано!";
  }
});

downloadBtn.addEventListener("click", () => {
  const blob = new Blob([resultText.value], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "golosar-transcript.txt";
  link.click();
  URL.revokeObjectURL(url);
});

document.getElementById("loginBtn").addEventListener("click", () => dialog.showModal());
document.querySelector(".close").addEventListener("click", () => dialog.close());
