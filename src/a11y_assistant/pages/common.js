const key = document.querySelector('meta[name="api-key"]').content;

/** Calls the API. Throws an error whose message can be shown to the person. */
export async function call(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: body ? "POST" : "GET",
      headers: { "X-API-Key": key, ...(body && { "Content-Type": "application/json" }) },
      body: body && JSON.stringify(body),
    });
  } catch {
    throw new Error("O assistente está fechado. Abra pelo atalho e tente de novo.");
  }
  if (response.ok) return response.json();
  const error = new Error(MESSAGES[response.status] ?? "Algo deu errado. Tente de novo.");
  error.status = response.status;
  throw error;
}

const MESSAGES = {
  401: "O assistente foi reiniciado. Recarregue esta página e tente de novo.",
  409: "Esta pergunta já foi revisada.",
  422: "O texto está vazio ou longo demais. O limite é de 2.000 caracteres.",
  503: "O modelo não respondeu. Se você usa o modelo local, confira se o Ollama está aberto.",
};

export function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

const COMMON_WORDS = {
  en: "the of is are and that this it not with to be must does which from what how who can i my",
  "pt-BR": "o os um uma em não é são das dos da com mais ou qual quem você meu minha pelo pela",
  es: "el los las una y en es son del con lo cuál qué quién cuánto mi más según para",
};

/** A guess, so that a screen reader reads each text with the right voice. */
export function languageOf(text) {
  const words = text.toLowerCase().match(/\p{L}+/gu) ?? [];
  let best = ["pt-BR", 0];
  for (const [language, common] of Object.entries(COMMON_WORDS)) {
    const list = common.split(" ");
    const count = words.filter((word) => list.includes(word)).length;
    if (count > best[1]) best = [language, count];
  }
  return best[0];
}

/** The list of sources. `prefix` keeps the ids of different answers apart. */
export function sourceList(citations, prefix) {
  const list = element("ol", { className: "sources" });
  for (const { number, title, section, source } of citations) {
    const label = section && section !== title ? `${title}, ${section}` : title;
    const name = /^https?:\/\//.test(source)
      ? element("a", { href: source, target: "_blank", rel: "noreferrer" }, label)
      : label;
    const item = element("li", { value: number, id: `${prefix}-${number}` }, name);
    item.lang = languageOf(label);
    list.append(item);
  }
  return list;
}
