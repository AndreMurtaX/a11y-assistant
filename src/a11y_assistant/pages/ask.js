import { call, element, languageOf, sourceList } from "./common.js";

const $ = (id) => document.getElementById(id);
const [form, question, send, status, answers] =
  ["form", "question", "send", "status", "answers"].map($);
const STORE = "a11y-questions";
const CHECK_EVERY = 5000;
let busy = false;

// The questions of this browser, newest first: { id, question }. The answers stay in the server.
const saved = () => JSON.parse(localStorage.getItem(STORE) ?? "[]");
const save = (items) => localStorage.setItem(STORE, JSON.stringify(items.slice(0, 20)));

function answerText(outcome) {
  const shown = new Set(outcome.citations.map((item) => item.number));
  return outcome.answer.split(/\n+/).map((line) => {
    const paragraph = element("p", { lang: languageOf(line) });
    for (const part of line.split(/(\[[\d,\s]+\])/)) {
      const numbers = /^\[/.test(part) ? part.match(/\d+/g).map(Number) : [];
      if (!numbers.length || !numbers.every((number) => shown.has(number))) {
        paragraph.append(part);
        continue;
      }
      for (const number of numbers) {
        const link = element("a", { href: `#s-${outcome.thread_id}-${number}` }, `[${number}]`);
        link.setAttribute("aria-label", `Fonte ${number}`);
        link.className = "cite";
        paragraph.append(link);
      }
    }
    return paragraph;
  });
}

function body(outcome) {
  if (outcome.status === "pending_review") {
    return [
      element("p", { className: "waiting" }, "Uma pessoa vai revisar esta resposta antes de " +
        "você ver. Isso acontece com dúvidas sobre um caso pessoal ou quando a verificação " +
        "automática não aprova o texto."),
      element("p", {}, "A resposta aparece aqui, mesmo que você feche a página e volte depois."),
    ];
  }
  if (outcome.answer === null) {
    return [element("p", { className: "error" }, "Esta pergunta não foi concluída. Faça de novo.")];
  }
  const parts = answerText(outcome);
  if (outcome.citations.length) {
    parts.push(element("h3", {}, "Fontes"), sourceList(outcome.citations, `s-${outcome.thread_id}`));
  }
  return parts;
}

function card(text, outcome) {
  const title = element("h2", { lang: languageOf(text), tabIndex: -1 }, text);
  const article = element("article", { id: `q-${outcome.thread_id}` }, title,
    element("div", { className: "body" }, ...body(outcome)));
  article.dataset.status = outcome.status;
  return article;
}

function refresh() {
  $("examples").hidden = answers.children.length > 0;
  $("clear-box").hidden = answers.children.length === 0;
}

async function ask(text) {
  if (busy || !text.trim()) return;
  busy = true;
  send.setAttribute("aria-disabled", "true");
  $("error").textContent = "";
  status.textContent = "Procurando nas fontes e conferindo a resposta…";
  question.value = "";
  // A local model is loaded into memory by the first question.
  const slow = setTimeout(() => {
    status.textContent = "Ainda trabalhando. A primeira pergunta depois de abrir pode levar cerca de um minuto.";
  }, 8000);
  try {
    const outcome = await call("/ask", { question: text });
    save([{ id: outcome.thread_id, question: text.trim() }, ...saved()]);
    const article = card(text.trim(), outcome);
    answers.prepend(article);
    refresh();
    // Not if the person is already writing the next question.
    if (!question.value) article.querySelector("h2").focus();
  } catch (error) {
    $("error").textContent = error.message;
    if (!question.value) question.value = text;
    question.focus();
  } finally {
    clearTimeout(slow);
    busy = false;
    send.removeAttribute("aria-disabled");
    status.textContent = "";
  }
}

async function checkWaiting() {
  for (const old of answers.querySelectorAll('[data-status="pending_review"]')) {
    try {
      const outcome = await call(`/ask/${old.id.slice(2)}`);
      if (outcome.status === "pending_review") continue;
      const text = old.querySelector("h2").textContent;
      old.replaceWith(card(text, outcome));
      status.textContent = `A revisão terminou: ${text}`;
    } catch {
      return; // Closed or restarted. The next question explains it.
    }
  }
}

async function restore() {
  const kept = [];
  for (const item of saved()) {
    try {
      const outcome = await call(`/ask/${item.id}`);
      kept.push(item);
      // A question asked while this runs is already on the page, and stays above.
      if (!$(`q-${item.id}`)) answers.append(card(item.question, outcome));
    } catch (error) {
      if (error.status !== 404) kept.push(item);
    }
  }
  const ids = new Set(kept.map((item) => item.id));
  save([...saved().filter((item) => !ids.has(item.id) && $(`q-${item.id}`)), ...kept]);
  refresh();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(question.value);
});
question.addEventListener("keydown", (event) => {
  // isComposing: Enter also confirms a character in some keyboards.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
$("examples").addEventListener("click", (event) => {
  if (event.target.matches("button")) ask(event.target.textContent);
});
$("clear").addEventListener("click", () => {
  save([]);
  answers.replaceChildren();
  refresh();
  question.focus();
});

await restore();
setInterval(checkWaiting, CHECK_EVERY);
