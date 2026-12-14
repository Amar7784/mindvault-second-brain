// MindVault web UI: plain JavaScript, no build step.
const $ = (id) => document.getElementById(id);
const state = { vault: null, chatId: null, token: localStorage.getItem("mindvault-token") || "", blobs: {} };

const SUGGESTIONS = {
  "product-team": ["How much is the Team plan per month?", "Who owns offline mode?",
                   "What is the first response time for P1 incidents?", "Remember that the Q4 board meeting is on November 12"],
  "travel": ["What time does my flight to Lisbon leave?", "And when does it land?",
             "Which restaurant did Sofia recommend for dinner?", "Remember that Sam is allergic to peanuts"],
};
// In the public demo, everything you change lives in a private copy tied to this browser tab.
const SESSION_KEY = "mindvault-session";
function sessionId() {
  let sid = sessionStorage.getItem(SESSION_KEY);
  if (!sid) {
    const bytes = crypto.getRandomValues(new Uint8Array(24));
    sid = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    sessionStorage.setItem(SESSION_KEY, sid);
  }
  return sid;
}
const safeUrl = (u) => (typeof u === "string" && /^https:\/\//.test(u) ? u : null);

const DEFAULT_SUGGESTIONS = ["What is in this vault?", "Remember that …"];

async function api(path, options = {}) {
  const headers = Object.assign({ "X-MindVault-Session": sessionId() }, options.headers || {});
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  if (options.json !== undefined) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(options.json);
  }
  const res = await fetch(path, { ...options, headers });
  if (res.status === 401) {
    const token = prompt("This MindVault needs an API token:");
    if (token) { state.token = token; localStorage.setItem("mindvault-token", token); return api(path, options); }
  }
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return options.raw ? res : res.json();
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function kindTag(kind) { return el("span", { class: `tag ${kind}` }, kind === "image" ? "IMG" : kind.toUpperCase()); }

// ---------- sidebar ----------
async function loadVaults(select) {
  const vaults = await api("/api/vaults");
  const list = $("vaults");
  list.replaceChildren(...vaults.map((v) => el("li", {
    class: v.name === (select || state.vault) ? "active" : "",
    onclick: () => openVault(v.name),
  }, v.name, el("small", {}, `${v.documents} files`))));
  if (!vaults.length) list.replaceChildren(el("li", { class: "muted" }, "No vaults yet"));
  return vaults;
}

async function openVault(name) {
  state.vault = name;
  state.chatId = null;
  localStorage.setItem("mindvault-vault", name);
  $("vault-title").textContent = name;
  await Promise.all([loadVaults(name), loadDocs(), loadMemory()]);
  resetChat();
}

async function loadDocs() {
  const docs = await api(`/api/vaults/${state.vault}/documents`);
  $("docs").replaceChildren(...docs.map((d) => el("li", { title: `${d.chunks} chunks, ${d.size_kb} KB` },
    kindTag(d.kind), el("span", { class: "name" }, d.name), d.ocr ? el("span", { class: "tag ocr" }, "OCR") : null)));
  if (!docs.length) $("docs").replaceChildren(el("li", { class: "muted" }, "No files yet"));
}

async function loadMemory() {
  const mem = await api(`/api/vaults/${state.vault}/memory`);
  $("notes").replaceChildren(...mem.notes.slice().reverse().map((n) => el("li", {},
    el("span", {}, n.text),
    el("button", { title: "Forget this", onclick: () => forget(n.id) }, "×"))));
  if (!mem.notes.length) $("notes").replaceChildren(el("li", { class: "muted", style: "background:none;padding:0" }, "Nothing remembered yet"));
  $("chats").replaceChildren(...mem.chats.slice(0, 8).map((c) => el("li", {
    class: c.id === state.chatId ? "active" : "", onclick: () => openChat(c.id),
  }, el("span", {}, c.title), el("button", { title: "Delete chat", onclick: (e) => { e.stopPropagation(); deleteChat(c.id); } }, "×"))));
}

async function forget(id) { await api(`/api/vaults/${state.vault}/memory/${id}`, { method: "DELETE" }); loadMemory(); }
async function deleteChat(id) {
  await api(`/api/vaults/${state.vault}/chats/${id}`, { method: "DELETE" });
  if (id === state.chatId) resetChat();
  loadMemory();
}

// ---------- chat ----------
function resetChat() {
  state.chatId = null;
  const sugg = SUGGESTIONS[state.vault] || DEFAULT_SUGGESTIONS;
  $("suggestions").replaceChildren(...sugg.map((q) => el("button", { onclick: () => ask(q) }, q)));
  $("messages").replaceChildren($("empty"));
  $("empty").style.display = "";
  document.querySelectorAll("#chats li").forEach((li) => li.classList.remove("active"));
}

async function openChat(id) {
  const chat = await api(`/api/vaults/${state.vault}/chats/${id}`);
  state.chatId = id;
  $("empty").style.display = "none";
  $("messages").replaceChildren($("empty"));
  for (const turn of chat.turns) {
    if (turn.role === "user") addUser(turn.text);
    else addBot({ answer: turn.text, refused: turn.refused, sources: turn.sources || [], query: "", remembered: null });
  }
  loadMemory();
}

function addUser(text) {
  $("messages").append(el("div", { class: "msg user" }, el("div", { class: "bubble" }, text)));
  scroll();
}

function renderAnswer(text) {
  // Turn [1] markers into superscripts; everything else stays plain text.
  const node = el("div", { class: "answer" });
  text.split(/(\[\d+\])/).forEach((part) => {
    const m = part.match(/^\[(\d+)\]$/);
    node.append(m ? el("sup", {}, m[1]) : document.createTextNode(part));
  });
  return node;
}

async function thumb(url) {
  if (!state.blobs[url]) {
    state.blobs[url] = api(url, { raw: true }).then((r) => r.blob()).then((b) => URL.createObjectURL(b));
  }
  return state.blobs[url];
}

function sourceCard(s) {
  const img = el("img", { class: "thumb", alt: "" });
  const isImage = s.kind === "image" && s.file_url;
  if (isImage) thumb(s.file_url).then((u) => { img.src = u; }).catch(() => img.remove());
  const where = [s.page ? `page ${s.page}` : null, s.section && s.section !== s.document ? s.section : null].filter(Boolean).join(" · ");
  const ranks = [s.keyword_rank ? `keyword #${s.keyword_rank}` : null, s.vector_rank ? `vector #${s.vector_rank}` : null].filter(Boolean).join(", ");
  const open = s.file_url ? async () => window.open(await thumb(s.file_url), "_blank") : null;
  return el("div", { class: "source", style: open ? "cursor:pointer" : "", onclick: open || (() => {}) },
    isImage ? img : null,
    el("div", { class: "body" },
      el("div", { class: "title" }, el("span", { class: "n" }, `[${s.n}]`), s.kind === "memory" ? "Memory note" : s.document),
      el("div", { class: "meta" }, kindTag(s.kind), s.method === "ocr" ? el("span", { class: "tag ocr" }, "OCR") : null,
        where ? el("span", { class: "muted small" }, where) : null),
      el("div", { class: "snippet" }, s.snippet),
      el("div", { class: "why" }, `relevance ${s.relevance.toFixed(2)}${ranks ? " · " + ranks : ""}`)));
}

function addBot(r) {
  const cls = r.remembered ? "remembered" : r.refused ? "refused" : "";
  const status = r.remembered ? el("div", { class: "status memory" }, "Saved to this vault's memory")
    : r.refused ? el("div", { class: "status refused" }, "Not in this vault, so no answer")
    : el("div", { class: "status ok" }, `Answered from ${r.sources.length} source${r.sources.length === 1 ? "" : "s"}`);
  const extras = [];
  if (r.query && r.lastQuestion && r.query !== r.lastQuestion) extras.push(el("div", { class: "searched" }, `Searched for: ${r.query}`));
  if (r.sources.length) extras.push(el("div", { class: "sources" }, r.sources.map(sourceCard)));
  $("messages").append(el("div", { class: `msg bot ${cls}` }, el("div", { class: "bubble" }, status, renderAnswer(r.answer), extras)));
  scroll();
}

function scroll() { const m = $("messages"); m.scrollTop = m.scrollHeight; }

async function ask(question) {
  question = question.trim();
  if (!question || !state.vault) return;
  $("empty").style.display = "none";
  addUser(question);
  $("question").value = "";
  const button = document.querySelector("#ask button");
  button.disabled = true;
  try {
    const r = await api(`/api/vaults/${state.vault}/ask`, { method: "POST", json: { question, chat_id: state.chatId } });
    state.chatId = r.chat_id;
    addBot({ ...r, lastQuestion: question });
    loadMemory();
  } catch (err) {
    addBot({ answer: `Something went wrong: ${err.message}`, refused: true, sources: [] });
  } finally {
    button.disabled = false;
    $("question").focus();
  }
}

// ---------- events ----------
$("ask").addEventListener("submit", (e) => { e.preventDefault(); ask($("question").value); });
$("new-chat").addEventListener("click", () => { resetChat(); loadMemory(); });
$("new-vault").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const { name } = await api("/api/vaults", { method: "POST", json: { name: $("new-vault-name").value } });
    $("new-vault-name").value = "";
    openVault(name);
  } catch (err) { alertInline(err.message); }
});
$("upload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  $("upload-status").textContent = state.demo
    ? `Reading ${file.name}… Reading a picture on the free demo server can take a minute or two.`
    : `Reading ${file.name}…`;
  try {
    const r = await api(`/api/vaults/${state.vault}/documents`, { method: "POST", body: form });
    $("upload-status").textContent = r.private
      ? `Added ${r.uploaded}. Only you can see it, and it is deleted in ${Math.round(r.expires_in_seconds / 60)} minutes.`
      : `Added ${r.uploaded}.`;
    await Promise.all([loadDocs(), loadVaults()]);
  } catch (err) { $("upload-status").textContent = `Upload failed: ${err.message}`; }
  e.target.value = "";
});
function alertInline(text) { $("upload-status").textContent = text; }

(async function init() {
  try {
    const health = await api("/api/health");
    $("provider").textContent = `Answers: ${health.llm_provider} · OCR: ${health.ocr_provider} · Search: ${health.search_mode} + ${health.reranker} rerank`;
    if (!health.allow_uploads) $("upload-label").hidden = true;
    if (health.demo_mode) {
      state.demo = true;
      const pdf = health.max_pdf_pages ? `, PDFs up to ${health.max_pdf_pages} pages` : "";
      $("demo-note").hidden = false;
      $("demo-note").textContent = `Live demo. Your questions, notes and files stay private to this browser tab and are deleted after ${health.demo_session_minutes} minutes (up to ${health.demo_max_uploads} files, ${health.max_upload_mb} MB each${pdf}).`;
    }
    const project = safeUrl(health.project_url), author = safeUrl(health.author_url);
    const links = [];
    if (project) links.push(el("div", {}, el("a", { href: project, target: "_blank", rel: "noopener" }, "Source code on GitHub")));
    if (health.author_name) {
      links.push(el("div", {}, "Built by ", author
        ? el("a", { href: author, target: "_blank", rel: "noopener" }, health.author_name) : health.author_name));
    }
    $("links").replaceChildren(...links);
    const vaults = await loadVaults();
    const saved = localStorage.getItem("mindvault-vault");
    const first = vaults.find((v) => v.name === saved) || vaults[0];
    if (first) openVault(first.name);
  } catch (err) {
    $("vaults").replaceChildren(el("li", { class: "muted" }, `Could not reach the API: ${err.message}`));
  }
})();
