/* quixote-gpt: la lupa de la próxima letra.

   Sin framework, en siete partes:
   1. Textos en inglés y en castellano (TEXTS) y el botón para cambiar de idioma.
   2. El estado: qué hay escrito, quién escribió cada letra y las perillas.
   3. Los pedidos a la API. Cada pedido nuevo cancela al anterior: nunca una respuesta vieja pisa
      a una nueva.
   4. Dibujar la hoja (el espejo debajo del campo de texto, y las candidatas que cuelgan de donde
      termina), las apuestas y a dónde miró.
   5. Que siga: las letras llegan de a una y se muestran a un ritmo que se pueda mirar.
   6. Aprendiendo a escribir.
   7. El arranque, y la espera cuando el servidor de la demo online está dormido.

   La misma página sirve para dos casos. En la compu (lens.py), la API está en el mismo lugar. En la
   demo online, la página está en GitHub Pages y la API en un servidor gratis que se duerme:
   build_page.py deja anotado dónde está, y la primera visita guardada para mostrar mientras tanto. */

"use strict";

const PACE_MS = 75; // una letra de "que siga" cada tanto: la GPU es más rápida que el ojo
const HOLD_MS = 900; // cuánto queda a la vista el último sorteo antes de pasar a lo que sigue
const LOOK_WAIT_MS = 40; // espera mínima entre tecla y pedido, para no preguntar de más
const LEARN_MS = 1100; // cuánto se queda en cada borrador "mirá cómo aprende"
const WASH = 0.5; // lo más fuerte que puede pintar el resaltador (para que la letra se lea)
const MOST = 5; // cuántas letras se nombran en "a dónde miró"
const HANGING = 5; // cuántas candidatas cuelgan del final del texto, como mucho
const HANGING_MIN = 0.02; // con menos chance que esto, no cuelga: sería una mancha
const MIN_JUDGED = 8; // con menos palabras escritas, "¿copia el libro?" no dice nada
const LANG_KEY = "quixote-gpt-lang";
const PORTFOLIO = { en: "https://lucas-arce6.github.io/", es: "https://lucas-arce6.github.io/es/" };
// Dónde está la API: vacío, en el mismo lugar que la página.
const API = document.querySelector('meta[name="quixote-gpt-api"]').content;
const REMOTE = API !== "";
const BUSY_RETRY_MS = 1000; // si está ocupado, cuánto se espera antes de probar una vez más
const WAKE_NOTICE_MS = 2500; // si tarda más que esto en contestar, se avisa que está despertando
const WAKE_RETRY_MS = 5000; // cada cuánto se le vuelve a golpear la puerta
const WAKE_ATTEMPT_MS = 20000; // cuánto se espera cada golpe
const WAKE_GIVE_UP_MS = 180000; // después de esto, se avisa que no despertó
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
    brokenDemo: "The model answered with an error. Reload the page to try again.",
    waking:
      "The model runs on a free server that falls asleep when nobody visits. It is waking up, " +
      "which takes about a minute.",
    meanwhile: "Meanwhile, further down you can watch how it learned to write.",
    asleep: "Its bets for your sentence appear here as soon as it wakes up.",
    gone: "The model did not wake up. Reload the page in a few minutes to try again.",
    busy: "Several people are making it write right now. Try again in a few seconds.",
    full: "The sheet is full. Delete some text or start over to go on.",
    forgotten: (n) =>
      `It remembers ${n} letters at most. The paler ones no longer count for its bet.`,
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
    aboutCode: "See the code and the measurements",
    code: "Code on GitHub",
    otherProjects: "See my other projects",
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
    brokenDemo: "El modelo contestó con un error. Recargá la página para probar de nuevo.",
    waking:
      "El modelo vive en un servidor gratis que se duerme cuando nadie lo visita. Se está " +
      "despertando: tarda cerca de un minuto.",
    meanwhile: "Mientras tanto, más abajo podés mirar cómo aprendió a escribir.",
    asleep: "Apenas se despierte, acá aparecen sus apuestas para tu frase.",
    gone: "El modelo no se despertó. Recargá la página en unos minutos para probar de nuevo.",
    busy: "Varias personas lo están haciendo escribir ahora. Probá de nuevo en unos segundos.",
    full: "La hoja está llena. Borrá un poco o empezá de nuevo para seguir.",
    forgotten: (n) =>
      `Se acuerda de ${n} letras como mucho. Las más claras ya no cuentan para su apuesta.`,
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
    aboutCode: "Ver el código y las mediciones",
    code: "El código en GitHub",
    otherProjects: "Ver mis otros proyectos",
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
  const asked = new URLSearchParams(location.search).get("lang"); // los links del portfolio lo piden
  if (asked === "es" || asked === "en") return asked;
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
  $("more").href = PORTFOLIO[lang];
  drawServer();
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
  forgotten: 0, // cuántas letras del principio ya no recordaba en esa respuesta
  draw: null, // el sorteo que se está mostrando: {letter, chance, rank}
  lastDraw: null, // el último sorteo, para la nota
  unknown: [], // letras que el libro no usa
  problem: null, // "offline" si la app no contesta, "broken" si contesta con un error
  awake: !REMOTE, // ¿el servidor de la demo está despierto? En la compu, siempre
  knocking: false, // ya se lo está esperando
  server: null, // el cartel del servidor: "waking", "gone", "busy" o nada
  stumbled: false, // despertó y el pedido volvió a fallar: a la segunda, no se insiste
  saved: null, // la primera visita guardada de la demo online (first-visit.json)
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

/** Un pedido al modelo. En la demo, si tarda, lo más probable es que se haya dormido: se avisa. */
async function post(path, body, signal) {
  let warned = false;
  const warn = () => {
    warned = true;
    showServer("waking");
  };
  const late = REMOTE ? setTimeout(warn, WAKE_NOTICE_MS) : 0;
  try {
    const response = await fetch(`${API}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    showServer(null); // contestó: está despierto
    state.stumbled = false;
    return response;
  } catch (error) {
    // El pedido falló. Si lo cortó uno más nuevo, el aviso sigue: se está esperando lo mismo.
    if (warned && error.name !== "AbortError") showServer(null);
    throw error;
  } finally {
    clearTimeout(late);
  }
}

/** Las letras que el modelo no conoce, si contestó eso. Ninguna: la respuesta sirve. */
async function unknownIn(response) {
  if (response.ok) return [];
  const detail = response.status === 422 ? (await response.json()).detail : null;
  if (detail && detail.code === "unknown_letters") return detail.letters;
  throw Object.assign(new Error(`HTTP ${response.status}`), { status: response.status });
}

/** Contestó mal o no contestó: son dos problemas distintos, y se arreglan en lugares distintos.
    En la demo, si no contestó es que se durmió: no es un problema, se lo espera. Pero si despierta
    y el mismo pedido vuelve a fallar, el problema es otro: golpear de nuevo no lo arregla. */
function noteProblem(error) {
  if (error.status === 429) {
    showServer("busy");
  } else if (!REMOTE) {
    state.problem = error.status ? "broken" : "offline";
  } else if (error.status || state.stumbled) {
    state.problem = "brokenDemo";
    state.stumbled = false;
  } else {
    state.stumbled = true;
    knock();
  }
}

/** Guarda una respuesta de la lupa para el texto `asked`. */
function keepLook(data, asked) {
  state.look = { data, text: asked };
  state.forgotten = Array.from(asked).length - data.attention.length;
}

/** No hay respuesta para lo que está escrito: tampoco se sabe qué letras olvidó. */
function dropLook() {
  state.look = null;
  state.forgotten = 0;
}

/** La respuesta guardada, si lo que hay en la hoja es la frase inicial con las perillas de fábrica. */
function savedLook() {
  const same = text() === state.book.start && !state.view;
  if (!state.saved || !same || state.temperature !== state.info.temperature.start) return null;
  return state.saved.looks[state.book.key] || null;
}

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
  const saved = asked ? savedLook() : null;
  if (!asked || saved || !state.awake) {
    dropLook();
    state.draw = state.problem = null;
    state.unknown = [];
    if (saved) keepLook(saved, asked);
    else if (asked) knock(); // cuando despierte, vuelve a pedir
    if (state.awake) showServer(null); // no hay nada que esperar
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
    if (data) keepLook(data, asked);
    else dropLook();
    state.unknown = unknown;
    state.problem = null;
  } catch (error) {
    if (looking !== mine || error.name === "AbortError") return;
    dropLook();
    noteProblem(error);
  }
  looking = null;
  state.draw = null;
  drawAll();
}

/** ¿Copia el libro? Juzga lo último que el modelo escribió de corrido: lo que puso la persona no. */
async function askCopy() {
  const end = state.byModel.lastIndexOf(true) + 1;
  if (!end || !state.awake) return;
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

/** Las letras que cuelgan: las candidatas para lo que sigue, una por renglón desde donde termina el
    texto, con más tinta cuanto más probable. En un sorteo cuelgan de la letra que salió, y son las
    que perdieron. Si la respuesta es de otro texto, o el último pedido falló, no hay ninguna: ahí
    mentirían. */
let hung = null; // de qué respuesta son las que están a la vista: solo las nuevas entran con movimiento
function hangingLetters() {
  const { look, draw } = state;
  if (state.problem || state.unknown.length) return null;
  const upTo = state.letters.length - (draw ? 1 : 0);
  if (!look || look.text !== state.letters.slice(0, upTo).join("")) return null;
  const letters = look.data.candidates
    .filter((one) => one.chance >= HANGING_MIN && !(draw && one.letter === draw.letter))
    .slice(0, draw ? HANGING - 1 : HANGING); // las que perdieron arrancan un renglón más abajo
  const box = document.createElement("span");
  box.className = look.data === hung || state.job ? "hanging" : "hanging fresh";
  hung = look.data;
  letters.forEach(({ letter, chance }, row) => {
    const line = document.createElement("span");
    line.style.setProperty("--row", row);
    // La raíz separa mejor las chicas: con la chance pelada, de la tercera en adelante no se ven.
    line.style.opacity = (0.22 + 0.78 * Math.sqrt(chance)).toFixed(2);
    if (letter === " ") {
      const blank = document.createElement("i");
      blank.className = "blank";
      line.append(blank);
    } else {
      line.textContent = letter === "\n" ? "¶" : letter;
    }
    box.append(line);
  });
  return box;
}

function drawSheet() {
  const { from, weights } = attentionOnSheet();
  const most = Math.max(...weights, 1e-9);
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
    if (i < state.forgotten) kinds.push("forgotten");
    if (unknown.has(letter)) kinds.push("unknown");
    if (state.draw && i === state.letters.length - 1) kinds.push("drawn"); // siempre la última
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
  add("\u200b", "tip");
  const hanging = hangingLetters();
  // Si salió un renglón nuevo, esa letra no está en ningún lado: cuelgan de donde sigue el texto.
  const drawn = state.draw?.letter === "\n" ? null : sheet.querySelector(".drawn");
  if (hanging) (drawn ?? sheet.lastChild).append(hanging);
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
        : state.server === "waking" && !state.look
          ? t("asleep")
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
    : state.forgotten > 0 && state.letters.length > state.forgotten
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

/** El cartel del servidor de la demo: va aparte, porque puede hacer falta antes que todo lo demás.
    Si está el renglón del portfolio (`waiting`), lo que él ya dice no se repite. */
let waiting = null;
function drawServer() {
  const says = state.server && !(waiting && ["waking", "gone"].includes(state.server));
  const message = [says && t(state.server), state.server === "waking" && t("meanwhile")]
    .filter(Boolean)
    .join(" ");
  if ($("wake-note").textContent !== message) $("wake-note").textContent = message;
}

function drawActions() {
  const ready =
    state.letters.length > 0 && !state.unknown.length && !state.problem && state.awake;
  const full = state.letters.length >= state.info.max_text;
  $("leaf").toggleAttribute("data-busy", Boolean(state.job));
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
    const name = document.createElement("b");
    name.textContent = NAMES[book.key] || book.title;
    label.append(radio, name, ` ${language}`);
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
  keepLook(step.look, text()); // lo que veía antes de tirar el dado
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
  keepInSight();
  // Al cambiar una perilla se corta un pedido y se manda otro: el lugar que dejó el primero puede
  // tardar una letra en liberarse. Por eso el primer "ocupado" se prueba de nuevo.
  let retried = false;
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
        retried = false;
        const reading = belowTheScreen() > 1; // subió a releer: no se lo arrastra de vuelta
        showStep(step);
        came++;
        left--;
        if (!calm.matches) {
          drawAll();
          if (!reading) keepInSight();
          if (left > 0) await pause(PACE_MS);
        }
      }
    } catch (error) {
      if (state.job !== job) return; // lo frenaron: cortar el pedido es lo que se buscaba
      if (error.status === 429 && !retried) {
        retried = true;
        await pause(BUSY_RETRY_MS);
        continue;
      }
      if (!job.changed) {
        noteProblem(error);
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
  if (state.problem || state.server === "busy") return;
  settleTimer = setTimeout(refreshLook, HOLD_MS); // el último sorteo queda un momento a la vista
  askCopy();
}

function stopWriting() {
  const job = state.job;
  if (!job) return;
  state.job = null;
  if (job.controller) job.controller.abort();
}

/** Cuánto de la hoja, con sus botones, quedó por debajo de la pantalla. */
const belowTheScreen = () =>
  $("mirror").getBoundingClientRect().bottom + $("actions").offsetHeight - window.innerHeight;

/** Si lo que se escribe se va por abajo de la pantalla, la acompaña, con los botones a la vista. */
function keepInSight() {
  const below = belowTheScreen();
  if (below > 0) window.scrollBy(0, below);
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
    const body = (state.saved && state.saved.samples[book.key]) || (await askDrafts(book));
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

async function askDrafts(book) {
  const response = await fetch(`${API}/api/samples/${encodeURIComponent(book.key)}`);
  return response.ok ? response.json() : { samples: [], start: "" };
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
  dropLook();
  state.draw = state.lastDraw = state.copy = state.problem = null;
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

function chooseLanguage(next) {
  try {
    localStorage.setItem(LANG_KEY, next);
  } catch {
    // sin localStorage: el idioma dura hasta recargar
  }
  setLanguage(next);
  $("temperature-value").textContent = number(state.temperature, 1);
}

/** El idioma anda aunque la app no conteste. Lo cambian los botones o la barra del portfolio. */
function listenLanguage() {
  for (const button of document.querySelectorAll("[data-lang]")) {
    button.addEventListener("click", () => chooseLanguage(button.dataset.lang));
  }
  addEventListener("demo:lang", (event) => chooseLanguage(event.detail));
}

/** Le pide la ficha de los modelos a la API. En la demo insiste: despertar tarda cerca de un minuto. */
async function askBooks() {
  const started = performance.now();
  for (;;) {
    try {
      const options = REMOTE ? { signal: AbortSignal.timeout(WAKE_ATTEMPT_MS) } : {};
      const response = await fetch(`${API}/api/books`, options);
      if (!response.ok) throw Object.assign(new Error(), { status: response.status });
      return await response.json();
    } catch (error) {
      if (!REMOTE || performance.now() - started > WAKE_GIVE_UP_MS) throw error;
      await pause(WAKE_RETRY_MS);
    }
  }
}

function showServer(notice) {
  if (state.server === notice) return;
  state.server = notice;
  if (notice === "gone") {
    waiting?.fail();
  } else {
    waiting?.done();
    waiting = null;
    // En la demo publicada, frame.js cuenta cuánto falta. Sin grabación: abajo ya hay qué mirar.
    if (notice === "waking") {
      waiting = window.demoFrame?.wait($("waiting"), "server", { film: false }) ?? null;
    }
  }
  drawServer();
  if (state.info) drawAll();
}

/** La demo online: golpea la puerta del servidor hasta que despierta y sigue con lo que haya en la
    hoja. Al abrir la página espera un ratito antes de avisar: si está despierto, contesta al toque. */
async function knock(noticeAfter = 0) {
  if (state.knocking) return;
  state.knocking = true;
  state.awake = false;
  const notice = setTimeout(showServer, noticeAfter, "waking");
  try {
    const info = await askBooks();
    state.awake = true;
    clearTimeout(notice);
    showServer(null);
    if (!state.info) {
      open(info); // no había primera visita guardada
    } else if (!state.job) {
      refreshLook();
      if (!state.copy) askCopy();
    }
  } catch {
    clearTimeout(notice);
    showServer("gone");
  }
  state.knocking = false;
}

/** La primera visita que guardó build_page.py. Sin ella la página anda igual, pero espera vacía. */
async function loadSaved() {
  try {
    const response = await fetch("first-visit.json");
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

/** Con la ficha de los modelos ya se puede mostrar todo lo demás. */
function open(info) {
  state.info = info;
  state.temperature = info.temperature.start;
  const knob = $("temperature");
  knob.min = info.temperature.min;
  knob.max = info.temperature.max;
  knob.value = state.temperature;
  $("temperature-value").textContent = number(state.temperature, 1);
  $("text").maxLength = info.max_text;
  listen();
  // La novela en el idioma de la página; la otra queda a un click.
  openBook((info.books.find((book) => book.language === lang) ?? info.books[0]).key);
  drawBooks();
}

async function begin() {
  setLanguage(pickLanguage());
  listenLanguage();
  if (REMOTE) {
    knock(WAKE_NOTICE_MS); // lo primero: cuanto antes se golpea la puerta, antes despierta
    const saved = await loadSaved();
    state.saved = saved;
    if (saved && !state.info) open(saved.books);
    return;
  }
  try {
    open(await askBooks());
  } catch (error) {
    noteProblem(error);
    $("bets-message").textContent = t(state.problem);
  }
}

begin();
