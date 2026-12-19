/* quixote-gpt: la lupa de la próxima letra.

   Sin framework, en siete partes:
   1. Textos en inglés y en castellano (TEXTS) y el botón para cambiar de idioma.
   2. El estado: qué hay escrito, quién escribió cada letra y las perillas.
   3. Los pedidos a la API. Cada pedido nuevo cancela al anterior: nunca una respuesta vieja pisa
      a una nueva.
   4. Dibujar la hoja (el espejo debajo del campo de texto), las apuestas y a dónde miró.
   5. Que siga: las letras llegan de a una y se muestran a un ritmo que se pueda mirar.
   6. Aprendiendo a escribir.
   7. El arranque. */

"use strict";

const PACE_MS = 75; // una letra de "que siga" cada tanto: la GPU es más rápida que el ojo
const HOLD_MS = 900; // cuánto queda a la vista el último sorteo antes de pasar a lo que sigue
const LOOK_WAIT_MS = 40; // espera mínima entre tecla y pedido, para no preguntar de más
const LEARN_MS = 1100; // cuánto se queda en cada borrador "mirá cómo aprende"
const WASH = 0.5; // lo más fuerte que puede pintar el resaltador (para que la letra se lea)
const MOST = 5; // cuántas letras se nombran en "a dónde miró"
const MIN_JUDGED = 8; // con menos palabras escritas, "¿copia el libro?" no dice nada
const LANG_KEY = "quixote-gpt-lang";
const NAMES = { "quixote-en": "Don Quixote", "quijote-es": "Don Quijote", fierro: "Martín Fierro" };

const $ = (id) => document.getElementById(id);
const calm = window.matchMedia("(prefers-reduced-motion: reduce)");

// --- 1. Textos ---------------------------------------------------------------------------
const TEXTS = {
  en: {
    langGroup: "Page language",
    title: "Which letter comes next?",
    lead:
      "This small GPT learned to write from a single novel, letter by letter. Write the start of " +
      "a sentence: it bets on the next letter and shows you where it looked.",
    bookLegend: "The novel it learned from",
    languages: { en: "in English", es: "in Spanish" },
    sheetLabel: "Your sentence",
    betsTitle: "Its bets for the next letter",
    space: "space",
    newLine: "new line",
    others: (n) => `the other ${n} letters`,
    addLetter: (letter, chance) => `Add ${letter}, ${chance}`,
    keepGoing: "Keep writing",
    stop: "Stop",
    oneMore: "Draw one letter",
    reset: "Start over",
    temperature: "Temperature",
    cold: "cold: plays it safe",
    hot: "hot: takes risks",
    drewFavourite: (letter, chance) => `It drew ${letter}, its favourite (${chance}).`,
    drew: (letter, chance) => `It drew ${letter}, which had ${chance}.`,
    empty: "Write at least one letter and its bets appear here.",
    unknown: (letters) =>
      `This novel never uses ${letters}, so the model has no number for it. Delete it to go on.`,
    offline: "The app is not answering. Check that lens.py is still running, then type again.",
    broken: "The app answered with an error. The terminal where lens.py runs says what happened.",
    full: "The sheet is full. Delete some text or start over to go on.",
    forgotten: (n) =>
      `It remembers the last ${n} letters. The paler ones no longer count for its bet.`,
    copied: (minWords, share, book) =>
      [`Underlined`, `: ${minWords} or more words in a row that are in the novel, word for word. ` +
       `That is ${share} of every 100 words of its latest stretch. A real passage of the novel ` +
       `shares ${book} of every 100 with the rest of the book.`],
    notCopied: (minWords) =>
      `None of it is in the novel word for word (looking for ${minWords} or more words in a row).`,
    lookedTitle: "Where it looked",
    lookedText:
      "Before betting, the last letter looks back at the ones before it. The blue shows where: " +
      "darker means it looked more.",
    lookedMost: "What it looked at most, in its place:",
    ofItsAttention: (chance) => `${chance} of its attention`,
    headsLegend: (n) => `Its ${n} heads`,
    allHeads: "All together",
    layer: "layer",
    headAria: (layer, head) => `Layer ${layer}, head ${head}`,
    headsAll: "The average of all of them. Pick one to see where it looks on its own.",
    headsOne: (layer, head) => `Only head ${head} of layer ${layer}.`,
    learningTitle: "How it learned to write",
    learningText:
      "The same opening, continued at different moments of its training. It began by knowing " +
      "nothing, not even what a word is.",
    momentAria: "Moment of its training",
    momentValue: (step) => `${step} corrections`,
    before: (per100) => `Before learning: it guesses ${per100} of every 100 letters.`,
    after: (step, per100) => `After ${step} corrections: it guesses ${per100} of every 100 letters.`,
    play: "Watch it learn",
    stopPlay: "Stop",
    used: "This is the moment the lens uses.",
    memorising: "From here on it starts to memorise the novel, so the lens does not use it.",
    aboutTitle: "What it is, and what it is not",
    aboutAttention:
      "Where it looked is not why it bet. The heads work together, layer after layer, and the " +
      "blue shows their attention, not their reasons.",
    aboutScale: (millions, per100) =>
      `It has ${millions} million numbers, and on pages it did not study it guesses ${per100} of ` +
      "every 100 letters at the first try. GPT-3 has 175,000 million. This one has read one " +
      "novel: it makes up text in its style, and it cannot answer questions.",
    aboutSource:
      "It learned from John Ormsby's English translation (1885) and, in a separate model, from " +
      "Cervantes' original. Both texts come from Project Gutenberg.",
  },
  es: {
    langGroup: "Idioma de la página",
    title: "¿Qué letra sigue?",
    lead:
      "Este GPT chiquito aprendió a escribir con una sola novela, letra por letra. Escribí el " +
      "comienzo de una frase: apuesta a la letra que sigue y te muestra a dónde miró.",
    bookLegend: "La novela con la que aprendió",
    languages: { en: "en inglés", es: "en castellano" },
    sheetLabel: "Tu frase",
    betsTitle: "Sus apuestas para la próxima letra",
    space: "espacio",
    newLine: "renglón",
    others: (n) => `las otras ${n} letras`,
    addLetter: (letter, chance) => `Agregar ${letter}, ${chance}`,
    keepGoing: "Que siga",
    stop: "Frenar",
    oneMore: "Sortear una letra",
    reset: "Empezar de nuevo",
    temperature: "Temperatura",
    cold: "fría: va a lo seguro",
    hot: "caliente: se arriesga",
    drewFavourite: (letter, chance) => `Salió ${letter}, su favorita (${chance}).`,
    drew: (letter, chance) => `Salió ${letter}, que tenía ${chance}.`,
    empty: "Escribí al menos una letra y acá aparecen sus apuestas.",
    unknown: (letters) =>
      `Esta novela nunca usa ${letters}: el modelo no tiene un número para eso. Borralo para seguir.`,
    offline: "La app no contesta. Fijate que lens.py siga corriendo y volvé a escribir.",
    broken: "La app contestó con un error. En la terminal donde corre lens.py dice qué pasó.",
    full: "La hoja está llena. Borrá un poco o empezá de nuevo para seguir.",
    forgotten: (n) =>
      `Se acuerda de las últimas ${n} letras. Las más claras ya no cuentan para su apuesta.`,
    copied: (minWords, share, book) =>
      [`Subrayado`, `: ${minWords} palabras seguidas o más que están tal cual en la novela. Son ` +
       `${share} de cada 100 palabras de lo último que escribió. Un pasaje de verdad de la novela ` +
       `comparte ${book} de cada 100 con el resto del libro.`],
    notCopied: (minWords) =>
      `Nada de esto está tal cual en la novela (buscando ${minWords} palabras seguidas o más).`,
    lookedTitle: "A dónde miró",
    lookedText:
      "Antes de apostar, la última letra mira a las anteriores. El azul muestra a cuáles: más " +
      "oscuro, más miró.",
    lookedMost: "Lo que más miró, en su lugar:",
    ofItsAttention: (chance) => `${chance} de su atención`,
    headsLegend: (n) => `Sus ${n} cabezas`,
    allHeads: "Todas juntas",
    layer: "capa",
    headAria: (layer, head) => `Capa ${layer}, cabeza ${head}`,
    headsAll: "El promedio de todas. Elegí una para ver a dónde mira por su cuenta.",
    headsOne: (layer, head) => `Solo la cabeza ${head} de la capa ${layer}.`,
    learningTitle: "Cómo aprendió a escribir",
    learningText:
      "El mismo comienzo, continuado en distintos momentos de su entrenamiento. Arrancó sin " +
      "saber nada, ni siquiera qué es una palabra.",
    momentAria: "Momento del entrenamiento",
    momentValue: (step) => `${step} correcciones`,
    before: (per100) => `Antes de aprender: adivina ${per100} de cada 100 letras.`,
    after: (step, per100) => `Después de ${step} correcciones: adivina ${per100} de cada 100 letras.`,
    play: "Mirá cómo aprende",
    stopPlay: "Frenar",
    used: "Este es el momento que usa la lupa.",
    memorising: "De acá en más empieza a aprenderse la novela de memoria: la lupa no lo usa.",
    aboutTitle: "Qué es y qué no es",
    aboutAttention:
      "A dónde miró no es por qué apostó. Las cabezas trabajan juntas, capa tras capa, y el azul " +
      "muestra su atención, no sus razones.",
    aboutScale: (millions, per100) =>
      `Tiene ${millions} millones de números, y en páginas que no estudió adivina ${per100} de ` +
      "cada 100 letras a la primera. GPT-3 tiene 175.000 millones. Este leyó una sola novela: " +
      "inventa texto con su estilo y no puede contestar preguntas.",
    aboutSource:
      "Aprendió con el original de Cervantes y, en otro modelo aparte, con la traducción inglesa " +
      "de John Ormsby (1885). Los dos textos salen de Project Gutenberg.",
  },
};

let lang = "en";
const t = (key, ...args) => {
  const text = TEXTS[lang][key];
  return typeof text === "function" ? text(...args) : text;
};
const locale = () => (lang === "es" ? "es-AR" : "en-US");
const number = (value, digits = 0) =>
  value.toLocaleString(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits });

/** 0,264 → "26%" (en castellano, "26 %"). Lo casi nulo no se muestra como cero. */
function percent(value) {
  const sign = lang === "es" ? "\u00a0%" : "%";
  if (value < 0.005) return `<1${sign}`;
  if (value > 0.995 && value < 0.99999) return `>99${sign}`;
  return Math.round(value * 100) + sign;
}

/** El nombre de una letra que no se ve sola. */
const letterName = (letter) =>
  letter === " " ? t("space") : letter === "\n" ? t("newLine") : letter;
const quoted = (letter) =>
  /\s/.test(letter) ? letterName(letter) : lang === "es" ? `«${letter}»` : `“${letter}”`;

function pickLanguage() {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved in TEXTS) return saved;
  } catch {
    // sin localStorage (modo privado estricto): se elige por el navegador
  }
  return (navigator.language || "").toLowerCase().startsWith("es") ? "es" : "en";
}

function setLanguage(next) {
  lang = next;
  document.documentElement.lang = lang;
  for (const node of document.querySelectorAll("[data-i18n]")) node.textContent = t(node.dataset.i18n);
  for (const node of document.querySelectorAll("[data-i18n-aria]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nAria));
  }
  for (const button of document.querySelectorAll("[data-lang]")) {
    button.setAttribute("aria-pressed", String(button.dataset.lang === lang));
  }
  if (!state.info) {
    if (state.problem) $("bets-message").textContent = t(state.problem);
  } else {
    drawBooks();
    drawHeadGrid();
    drawAll();
    drawDraft();
  }
}

// --- 2. El estado ------------------------------------------------------------------------
const state = {
  info: null, // lo que contestó /api/books
  book: null, // la ficha del libro elegido
  sheets: {}, // la hoja de cada libro: {letters, byModel}, para volver a ella
  letters: [], // el texto, letra por letra
  byModel: [], // quién escribió cada una: true, el modelo
  view: null, // {layer, head}, o null: todas juntas
  temperature: 0.8,
  look: null, // lo último que contestó la lupa: {data, text}
  draw: null, // el sorteo que se está mostrando: {letter, chance, rank}
  lastDraw: null, // el último sorteo, para la nota
  unknown: [], // letras que el libro no usa
  problem: null, // "offline" si la app no contesta, "broken" si contesta con un error
  copy: null, // ¿copia el libro?: {from, report}
  job: null, // "que siga" en marcha
  drafts: [], // aprendiendo a escribir
  draftStart: "",
  moment: 0,
};
const text = () => state.letters.join("");

/** Los mismos arreglos que hace el servidor (`tidy`): así las dos partes cuentan igual las letras. */
function tidy(raw) {
  return raw
    .toWellFormed() // medio emoji (pegar más de lo que entra lo corta al medio) pasa a ser "�"
    .replace(/\r\n?/g, "\n")
    .normalize("NFC")
    .replace(/_/g, "")
    .replace(/[‘’]/g, "'")
    .replace(/[“”]/g, '"')
    .replace(/\u00a0/g, " ");
}

/** Cambia el texto y conserva quién escribió cada letra: lo que no cambió queda como estaba. */
function replaceText(next) {
  const before = state.letters;
  const after = Array.from(next);
  let head = 0;
  while (head < before.length && head < after.length && before[head] === after[head]) head++;
  let tail = 0;
  while (
    tail < before.length - head &&
    tail < after.length - head &&
    before[before.length - 1 - tail] === after[after.length - 1 - tail]
  ) tail++;
  const typed = new Array(after.length - head - tail).fill(false);
  state.byModel = [
    ...state.byModel.slice(0, head),
    ...typed,
    ...state.byModel.slice(before.length - tail),
  ];
  state.letters = after;
}

// --- 3. Los pedidos a la API --------------------------------------------------------------
let looking = null; // el pedido de la lupa en viaje
let lookTimer = 0;
let settleTimer = 0;

const knobs = () => ({ temperature: state.temperature, view: state.view });

function post(path, body, signal) {
  return fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

/** Las letras que el modelo no conoce, si contestó eso. Ninguna: la respuesta sirve. */
async function unknownIn(response) {
  if (response.ok) return [];
  const detail = response.status === 422 ? (await response.json()).detail : null;
  if (detail && detail.code === "unknown_letters") return detail.letters;
  throw Object.assign(new Error(`HTTP ${response.status}`), { answered: true });
}
/** Contestó mal o no contestó: son dos problemas distintos, y se arreglan en lugares distintos. */
const problemOf = (error) => (error.answered ? "broken" : "offline");

function cancelLook() {
  clearTimeout(lookTimer);
  clearTimeout(settleTimer);
  if (looking) looking.abort();
  looking = null;
}

/** Pide las apuestas para lo que hay escrito. Un pedido nuevo cancela al anterior. */
function refreshLook(wait = 0) {
  cancelLook();
  lookTimer = setTimeout(askLook, wait);
}

async function askLook() {
  const asked = text();
  if (!asked) {
    state.look = null;
    state.unknown = [];
    drawAll();
    return;
  }
  const mine = new AbortController();
  looking = mine;
  try {
    const response = await post("/api/look", { book: state.book.key, text: asked, ...knobs() }, mine.signal);
    const unknown = await unknownIn(response);
    const data = unknown.length ? null : await response.json();
    if (looking !== mine) return;
    state.look = data ? { data, text: asked } : null;
    state.unknown = unknown;
    state.problem = null;
  } catch (error) {
    if (looking !== mine || error.name === "AbortError") return;
    state.look = null;
    state.problem = problemOf(error);
  }
  looking = null;
  state.draw = null;
  drawAll();
}

/** ¿Copia el libro? Juzga lo último que el modelo escribió de corrido: lo que puso la persona no. */
async function askCopy() {
  const end = state.byModel.lastIndexOf(true) + 1;
  if (!end) return;
  const from = state.byModel.lastIndexOf(false, end - 1) + 1;
  const asked = text();
  const book = state.book;
  try {
    const response = await post("/api/copycheck", {
      book: book.key,
      start: state.letters.slice(0, from).join(""),
      text: state.letters.slice(from, end).join(""),
    });
    if (!response.ok) return;
    const report = await response.json();
    if (asked !== text() || book !== state.book) return; // ya cambió: este informe es de otro
    state.copy = { from, report };
    drawAll();
  } catch {
    // sin el control, la lupa sigue andando; si la app se cortó, lo dice el próximo pedido
  }
}

// --- 4. Dibujar ---------------------------------------------------------------------------
/** Cuánto se miró a cada letra de la hoja: {from, weights}. Vacío si la respuesta es de otro texto. */
function attentionOnSheet() {
  if (!state.look) return { from: 0, weights: [] };
  const now = text();
  if (!now.startsWith(state.look.text)) return { from: 0, weights: [] };
  const weights = state.look.data.attention;
  return { from: Array.from(state.look.text).length - weights.length, weights };
}

function drawSheet() {
  const { from, weights } = attentionOnSheet();
  const most = Math.max(...weights, 1e-9);
  const remembered = state.letters.length - state.book.memory;
  const unknown = new Set(state.unknown);
  const copied = new Array(state.letters.length).fill(false);
  if (state.copy) {
    for (const piece of state.copy.report.pieces) {
      copied.fill(true, state.copy.from + piece.start, state.copy.from + piece.end);
    }
  }
  // Las letras seguidas con la misma pinta van juntas en una etiqueta; las resaltadas, de a una.
  const sheet = document.createDocumentFragment();
  const add = (content, kind, wash = 0) => {
    const span = document.createElement("span");
    span.className = kind;
    span.textContent = content;
    if (wash) span.style.backgroundColor = `rgb(31 106 168 / ${wash.toFixed(3)})`;
    sheet.append(span);
  };
  let run = "";
  let runKind = "";
  state.letters.forEach((letter, i) => {
    const kinds = [];
    if (state.byModel[i]) kinds.push("by-model");
    if (copied[i]) kinds.push("copied");
    if (i < remembered) kinds.push("forgotten");
    if (unknown.has(letter)) kinds.push("unknown");
    if (state.draw && i === state.letters.length - 1) kinds.push("drawn");
    const kind = kinds.join(" ");
    const wash = i >= from ? (WASH * (weights[i - from] || 0)) / most : 0;
    const washed = wash >= 0.02 && letter !== "\n";
    if (run && (washed || kind !== runKind)) {
      add(run, runKind);
      run = "";
    }
    if (washed) {
      add(letter, kind, wash);
    } else {
      run += letter;
      runKind = kind;
    }
  });
  if (run) add(run, runKind);
  // Un carácter invisible al final: si el texto termina en un renglón nuevo, el espejo lo muestra.
  sheet.append("\u200b");
  $("mirror").replaceChildren(sheet);
}

function drawBets() {
  const list = $("bets");
  const message = state.problem
    ? t(state.problem)
    : state.unknown.length
      ? t("unknown", state.unknown.map(quoted).join(" "))
      : state.letters.length === 0
        ? t("empty")
        : "";
  if ($("bets-message").textContent !== message) $("bets-message").textContent = message;
  if (!state.look || message) {
    list.replaceChildren();
    return;
  }
  const { candidates, others, others_chance: othersChance } = state.look.data;
  // Las apuestas de un texto que ya cambió se ven hasta que llegan las nuevas, pero no se tocan.
  const old = Boolean(state.job) || state.look.text !== text();
  const rows = candidates.map((candidate, i) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "bet";
    button.disabled = old;
    button.dataset.letter = candidate.letter;
    button.setAttribute(
      "aria-label",
      t("addLetter", quoted(candidate.letter), percent(candidate.chance)),
    );
    const letter = document.createElement("span");
    letter.className = /\s/.test(candidate.letter) ? "bet-letter word" : "bet-letter";
    letter.textContent = letterName(candidate.letter);
    const bar = document.createElement("span");
    bar.className = "bet-bar";
    const fill = document.createElement("i");
    fill.style.width = `${candidate.chance * 100}%`;
    bar.append(fill);
    const chance = document.createElement("span");
    chance.className = "bet-chance";
    chance.textContent = percent(candidate.chance);
    button.append(letter, bar, chance);
    row.append(button);
    if (state.draw && state.draw.rank === i + 1) row.className = "drawn-row";
    return row;
  });
  if (others > 0) {
    const row = document.createElement("li");
    const line = document.createElement("span");
    line.className = "bet bet-others";
    const name = document.createElement("span");
    name.className = "bet-letter";
    name.textContent = t("others", others);
    const chance = document.createElement("span");
    chance.className = "bet-chance";
    chance.textContent = percent(othersChance);
    line.append(name, chance);
    row.append(line);
    if (state.draw && state.draw.rank > candidates.length) row.className = "drawn-row";
    rows.push(row);
  }
  list.replaceChildren(...rows);
}

function drawNotes() {
  const full = state.letters.length >= state.info.max_text;
  $("sheet-note").textContent = full
    ? t("full")
    : state.letters.length > state.book.memory
      ? t("forgotten", number(state.book.memory))
      : "";

  const copyNote = $("copy-note");
  copyNote.replaceChildren();
  if (state.copy && state.copy.report.words >= MIN_JUDGED) {
    const { report } = state.copy;
    if (report.pieces.length) {
      const [key, rest] = t(
        "copied",
        state.info.min_words,
        Math.round(report.copied * 100),
        Math.round(state.book.book_copied * 100),
      );
      const mark = document.createElement("span");
      mark.className = "key-copied";
      mark.textContent = key;
      copyNote.append(mark, rest);
    } else {
      copyNote.textContent = t("notCopied", state.info.min_words);
    }
  }

  const last = state.lastDraw;
  $("draw-note").textContent = last
    ? t(last.rank === 1 ? "drewFavourite" : "drew", quoted(last.letter), percent(last.chance))
    : "";
}

/** Las letras que más miró, con las de al lado para reconocer cuál es. */
function drawMost() {
  const { from, weights } = attentionOnSheet();
  const order = weights
    .map((weight, i) => ({ weight, i: from + i }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, MOST)
    .filter((item) => item.weight >= 0.005);
  const visible = (letter) => (letter === "\n" ? "¶" : letter);
  $("most").replaceChildren(
    ...order.map(({ weight, i }) => {
      const row = document.createElement("li");
      const around = document.createElement("span");
      around.className = "around";
      const mark = document.createElement("b");
      mark.textContent = visible(state.letters[i]);
      around.append(
        state.letters.slice(Math.max(0, i - 4), i).map(visible).join(""),
        mark,
        state.letters.slice(i + 1, i + 4).map(visible).join(""),
      );
      const share = document.createElement("span");
      share.textContent = t("ofItsAttention", percent(weight));
      row.append(around, share);
      return row;
    }),
  );
  $("most-label").hidden = order.length === 0;
}

function drawActions() {
  const ready = state.letters.length > 0 && !state.unknown.length && !state.problem;
  const full = state.letters.length >= state.info.max_text;
  $("keep-going").textContent = t(state.job ? "stop" : "keepGoing");
  $("keep-going").disabled = !state.job && (!ready || full);
  $("one-more").disabled = Boolean(state.job) || !ready || full;
  const field = $("text");
  field.readOnly = Boolean(state.job);
  if (field.value !== text()) field.value = text();
}

function drawHeadsNote() {
  const { layers, heads } = state.book;
  $("heads-legend").textContent = t("headsLegend", layers * heads);
  $("heads-note").textContent = state.view
    ? t("headsOne", state.view.layer, state.view.head)
    : t("headsAll");
}

function drawAll() {
  drawSheet();
  drawBets();
  drawMost();
  drawNotes();
  drawActions();
  drawHeadsNote();
  const { parameters, per_100: per100 } = state.book;
  $("about-scale").textContent =
    parameters && per100 ? t("aboutScale", number(parameters / 1e6, 1), per100) : "";
}

function drawBooks() {
  const box = $("books");
  for (const old of box.querySelectorAll("label")) old.remove();
  for (const book of state.info.books) {
    const label = document.createElement("label");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "book";
    radio.value = book.key;
    radio.checked = book === state.book;
    const language = t("languages")[book.language] || book.language;
    label.append(radio, `${NAMES[book.key] || book.title}, ${language}`);
    box.append(label);
  }
}

/** La grilla de cabezas: una fila por capa, una columna por cabeza. */
function drawHeadGrid() {
  const { layers, heads } = state.book;
  const grid = $("head-grid");
  grid.style.setProperty("--heads", heads);
  const cells = [document.createElement("span")];
  for (let head = 1; head <= heads; head++) {
    const name = document.createElement("span");
    name.className = "column-name";
    name.setAttribute("aria-hidden", "true");
    name.textContent = head;
    cells.push(name);
  }
  for (let layer = 1; layer <= layers; layer++) {
    const name = document.createElement("span");
    name.className = "row-name";
    name.setAttribute("aria-hidden", "true");
    name.textContent = `${t("layer")} ${layer}`;
    cells.push(name);
    for (let head = 1; head <= heads; head++) {
      const label = document.createElement("label");
      const radio = document.createElement("input");
      radio.type = "radio";
      radio.name = "view";
      radio.value = `${layer}-${head}`;
      radio.setAttribute("aria-label", t("headAria", layer, head));
      radio.checked = Boolean(state.view && state.view.layer === layer && state.view.head === head);
      label.title = t("headAria", layer, head);
      label.append(radio, document.createElement("span"));
      cells.push(label);
    }
  }
  grid.replaceChildren(...cells);
}

// --- 5. Que siga --------------------------------------------------------------------------
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

/** Las líneas de JSON de una respuesta que llega de a pedazos. */
async function* linesOf(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    rest += decoder.decode(value, { stream: true });
    const lines = rest.split("\n");
    rest = lines.pop();
    for (const line of lines) if (line) yield JSON.parse(line);
  }
}

function showStep(step) {
  state.look = { data: step.look, text: text() }; // lo que veía antes de tirar el dado
  state.letters.push(step.letter);
  state.byModel.push(true);
  state.draw = state.lastDraw = { letter: step.letter, chance: step.chance, rank: step.rank };
}

/** Escribe `left` letras. Si en el medio cambia una perilla, pide el resto con la perilla nueva. */
async function write(left) {
  stopWriting();
  cancelLook();
  const job = { controller: null, changed: false };
  state.job = job;
  state.copy = null;
  drawAll();
  while (left > 0 && state.job === job) {
    job.controller = new AbortController();
    job.changed = false;
    let came = 0;
    try {
      const response = await post(
        "/api/write",
        { book: state.book.key, text: text(), letters: left, ...knobs() },
        job.controller.signal,
      );
      const unknown = await unknownIn(response);
      if (state.job !== job) return;
      state.unknown = unknown;
      if (unknown.length) break;
      for await (const step of linesOf(response)) {
        if (state.job !== job || job.changed) break;
        showStep(step);
        came++;
        left--;
        if (!calm.matches) {
          drawAll();
          keepInSight();
          if (left > 0) await pause(PACE_MS);
        }
      }
    } catch (error) {
      if (state.job !== job) return; // lo frenaron: cortar el pedido es lo que se buscaba
      if (!job.changed) {
        state.problem = problemOf(error);
        break;
      }
    }
    if (!job.changed && came === 0) break; // la hoja está llena
  }
  if (state.job === job) finishWriting(); // si lo frenaron, ya se ocupó quien lo frenó
}

function finishWriting() {
  state.job = null;
  drawAll();
  if (state.problem) return;
  settleTimer = setTimeout(refreshLook, HOLD_MS); // el último sorteo queda un momento a la vista
  askCopy();
}

function stopWriting() {
  const job = state.job;
  if (!job) return;
  state.job = null;
  if (job.controller) job.controller.abort();
}

/** Si lo que se escribe se va por abajo de la pantalla, la acompaña. */
function keepInSight() {
  const end = $("mirror").getBoundingClientRect().bottom;
  if (end > window.innerHeight) window.scrollBy(0, end - window.innerHeight + 60);
}

/** Cambió la temperatura o la cabeza: vale desde la próxima letra, o para lo que ya se ve. */
function knobChanged() {
  if (state.job) {
    state.job.changed = true;
    if (state.job.controller) state.job.controller.abort();
  } else if (state.letters.length) {
    refreshLook(LOOK_WAIT_MS);
  }
  drawHeadsNote();
}

// --- 6. Aprendiendo a escribir --------------------------------------------------------------
let playing = 0;

async function loadDrafts() {
  const book = state.book;
  stopPlaying();
  try {
    const response = await fetch(`/api/samples/${encodeURIComponent(book.key)}`);
    const body = response.ok ? await response.json() : { samples: [], start: "" };
    if (state.book !== book) return;
    state.drafts = body.samples;
    state.draftStart = body.start;
  } catch {
    state.drafts = [];
  }
  $("learning").hidden = state.drafts.length === 0;
  state.moment = Math.min(state.moment, Math.max(0, state.drafts.length - 1));
  $("moment").max = Math.max(0, state.drafts.length - 1);
  drawDraft();
}

function drawDraft() {
  $("play").textContent = t(playing ? "stopPlay" : "play");
  const draft = state.drafts[state.moment];
  if (!draft) return;
  const step = number(draft.step);
  const written = document.createElement("span");
  written.className = "by-model";
  written.textContent = draft.text;
  $("draft").replaceChildren(state.draftStart, written);
  $("draft-count").textContent =
    draft.step === 0 ? t("before", draft.per_100) : t("after", step, draft.per_100);
  const best = state.book.best_step;
  $("draft-note").textContent =
    best === null || draft.step < best ? "" : t(draft.step === best ? "used" : "memorising");
  $("moment").value = state.moment;
  $("moment").setAttribute("aria-valuetext", t("momentValue", step));
}

function stopPlaying() {
  clearInterval(playing);
  playing = 0;
}

function togglePlaying() {
  if (playing) {
    stopPlaying();
  } else {
    if (state.moment >= state.drafts.length - 1) state.moment = 0;
    playing = setInterval(() => {
      state.moment++;
      if (state.moment >= state.drafts.length - 1) stopPlaying();
      drawDraft();
    }, LEARN_MS);
  }
  drawDraft();
}

// --- 7. El arranque ------------------------------------------------------------------------
function openBook(key) {
  stopWriting();
  if (state.book) state.sheets[state.book.key] = { letters: state.letters, byModel: state.byModel };
  state.book = state.info.books.find((book) => book.key === key);
  const sheet = state.sheets[key] || freshSheet();
  state.letters = sheet.letters;
  state.byModel = sheet.byModel;
  forget();
  if (state.view && (state.view.layer > state.book.layers || state.view.head > state.book.heads)) {
    state.view = null;
  }
  $("text").lang = state.book.language;
  drawHeadGrid();
  document.querySelector('input[name="view"][value=""]').checked = state.view === null;
  drawAll();
  refreshLook();
  loadDrafts();
}

function freshSheet() {
  const letters = Array.from(state.book.start);
  return { letters, byModel: letters.map(() => false) };
}

/** Olvida todo lo que se sabía del texto anterior. */
function forget() {
  state.look = state.draw = state.lastDraw = state.copy = state.problem = null;
  state.unknown = [];
}

function listen() {
  $("text").addEventListener("input", (event) => {
    const field = event.target;
    const clean = tidy(field.value);
    if (clean !== field.value) {
      const caret = tidy(field.value.slice(0, field.selectionStart)).length;
      field.value = clean;
      field.setSelectionRange(caret, caret);
    }
    replaceText(clean);
    state.copy = state.lastDraw = state.draw = null;
    drawAll();
    refreshLook(LOOK_WAIT_MS);
  });
  $("bets").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-letter]");
    if (!button || state.letters.length >= state.info.max_text) return;
    replaceText(text() + button.dataset.letter);
    state.copy = state.lastDraw = state.draw = null;
    drawAll();
    refreshLook();
  });
  $("keep-going").addEventListener("click", () => {
    if (state.job) {
      stopWriting();
      finishWriting();
    } else {
      write(state.info.letters);
    }
  });
  $("one-more").addEventListener("click", () => write(1));
  $("reset").addEventListener("click", () => {
    stopWriting();
    Object.assign(state, freshSheet());
    forget();
    drawAll();
    refreshLook();
    $("text").focus();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && state.job) {
      stopWriting();
      finishWriting();
    }
  });
  $("temperature").addEventListener("input", (event) => {
    state.temperature = Number(event.target.value);
    $("temperature-value").textContent = number(state.temperature, 1);
    knobChanged();
  });
  $("heads").addEventListener("change", (event) => {
    const [layer, head] = event.target.value.split("-").map(Number);
    state.view = event.target.value ? { layer, head } : null;
    knobChanged();
  });
  $("books").addEventListener("change", (event) => openBook(event.target.value));
  $("moment").addEventListener("input", (event) => {
    stopPlaying();
    state.moment = Number(event.target.value);
    drawDraft();
  });
  $("play").addEventListener("click", togglePlaying);
}

/** El idioma anda aunque la app no conteste. */
function listenLanguage() {
  for (const button of document.querySelectorAll("[data-lang]")) {
    button.addEventListener("click", () => {
      try {
        localStorage.setItem(LANG_KEY, button.dataset.lang);
      } catch {
        // sin localStorage: el idioma dura hasta recargar
      }
      setLanguage(button.dataset.lang);
      $("temperature-value").textContent = number(state.temperature, 1);
    });
  }
}

async function begin() {
  setLanguage(pickLanguage());
  listenLanguage();
  let info;
  try {
    const response = await fetch("/api/books");
    if (!response.ok) throw Object.assign(new Error(), { answered: true });
    info = await response.json();
  } catch (error) {
    state.problem = problemOf(error);
    $("bets-message").textContent = t(state.problem);
    return;
  }
  state.info = info;
  state.temperature = info.temperature.start;
  const knob = $("temperature");
  knob.min = info.temperature.min;
  knob.max = info.temperature.max;
  knob.value = state.temperature;
  $("temperature-value").textContent = number(state.temperature, 1);
  $("text").maxLength = info.max_text;
  listen();
  openBook(info.books[0].key);
  drawBooks();
}

begin();
