import { call, element, languageOf, sourceList } from "./common.js";

const list = document.getElementById("list");
const status = document.getElementById("status");

function count() {
  const left = list.children.length;
  if (!left) return "Nenhuma resposta à espera de revisão.";
  return left === 1 ? "1 resposta à espera." : `${left} respostas à espera.`;
}

function card(item) {
  const id = item.thread_id;
  const draft = element("textarea", {
    id: `d-${id}`, rows: 6, value: item.draft, lang: languageOf(item.draft),
  });
  const error = element("p", { className: "error" });
  error.setAttribute("role", "alert");
  const approve = element("button", { type: "button", className: "main" }, "Aprovar e enviar");
  const reject = element("button", { type: "button" }, "Recusar");
  const reason = item.category === "sensitive"
    ? "Motivo: a pergunta parece tratar de um caso pessoal, jurídico ou de saúde."
    : "Motivo: a verificação automática não aprovou o texto.";

  const article = element("article", {},
    element("h2", { lang: languageOf(item.question) }, item.question),
    element("div", { className: "body" },
      element("p", {}, reason),
      ...(item.feedback
        ? [element("p", {}, "Observação da verificação: ",
            element("span", { lang: languageOf(item.feedback) }, item.feedback))]
        : []),
      element("label", { htmlFor: draft.id }, "Resposta proposta"),
      draft,
      element("div", { className: "row" }, approve, reject),
      element("p", { className: "hint" },
        "Se você recusar, a pessoa lê que não foi possível dar uma resposta confiável."),
      error,
      element("h3", {}, "Fontes consultadas"),
      sourceList(item.sources, `s-${id}`)));

  async function decide(decision, done) {
    approve.disabled = reject.disabled = true;
    error.textContent = "";
    try {
      await call(`/reviews/${id}`, decision);
      article.remove();
      status.textContent = `${done} ${count()}`;
      status.focus();
    } catch (problem) {
      error.textContent = problem.message;
      approve.disabled = reject.disabled = false;
    }
  }
  approve.addEventListener("click", () => {
    const text = draft.value.trim();
    if (!text) {
      error.textContent = "Escreva a resposta antes de aprovar.";
      draft.focus();
      return;
    }
    const changed = text !== item.draft.trim();
    decide({ approved: true, ...(changed && { answer: text }) }, "Resposta enviada.");
  });
  reject.addEventListener("click", () => decide({ approved: false }, "Resposta recusada."));
  return article;
}

try {
  list.append(...(await call("/reviews")).map(card));
  status.textContent = count();
} catch (error) {
  status.textContent = error.message;
}
