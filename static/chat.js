const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const fileInput = document.getElementById("file-input");
const uploadStatus = document.getElementById("upload-status");
const docListEl = document.getElementById("doc-list");

let history = [];

function clearEmptyState() {
  const empty = messagesEl.querySelector(".empty-state");
  if (empty) empty.remove();
}

function addMessage(role, text) {
  clearEmptyState();
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;
  const roleLabel = document.createElement("div");
  roleLabel.className = "msg-role";
  roleLabel.textContent = role === "user" ? "You" : "Assistant";
  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.textContent = text;
  wrap.appendChild(roleLabel);
  wrap.appendChild(bubble);
  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return { wrap, bubble };
}

function renderSources(wrap, sources) {
  if (!sources || sources.length === 0) return;
  const box = document.createElement("div");
  box.className = "sources";
  sources.forEach((s, i) => {
    const div = document.createElement("div");
    div.className = "source";
    div.innerHTML = `<b>[${i + 1}]</b> ${s.filename} — chunk ${s.chunk_index} (score ${s.score.toFixed(3)})`;
    box.appendChild(div);
  });
  wrap.appendChild(box);
}

async function refreshDocuments() {
  try {
    const res = await fetch("/api/documents");
    const docs = await res.json();
    docListEl.innerHTML = "";
    if (docs.length === 0) {
      docListEl.innerHTML = '<li class="doc-item doc-meta">No documents yet</li>';
      return;
    }
    for (const doc of docs) {
      const li = document.createElement("li");
      li.className = "doc-item";
      li.innerHTML = `<div class="doc-name">${doc.filename}</div><div class="doc-meta">${doc.num_chunks} chunks · ${doc.language}</div>`;
      docListEl.appendChild(li);
    }
  } catch (e) {
    // sidebar is non-critical; ignore transient failures
  }
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0];
  if (!file) return;
  uploadStatus.textContent = `Indexing ${file.name}…`;
  uploadStatus.className = "upload-status";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    uploadStatus.textContent = `Indexed ${data.document.filename} (${data.document.num_chunks} chunks)`;
    uploadStatus.className = "upload-status ok";
    await refreshDocuments();
  } catch (e) {
    uploadStatus.textContent = e.message;
    uploadStatus.className = "upload-status error";
  } finally {
    fileInput.value = "";
  }
});

async function sendMessage(message) {
  addMessage("user", message);
  history.push({ role: "user", content: message });

  const { wrap, bubble } = addMessage("assistant", "");
  bubble.innerHTML = '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>';

  sendBtn.disabled = true;
  let assistantText = "";
  let firstToken = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history: history.slice(0, -1) }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const rawEvent = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);

        const eventMatch = rawEvent.match(/^event: (.+)$/m);
        const dataMatch = rawEvent.match(/^data: (.+)$/m);
        if (!eventMatch || !dataMatch) continue;

        const eventType = eventMatch[1];
        const data = JSON.parse(dataMatch[1]);

        if (eventType === "sources") {
          renderSources(wrap, data);
        } else if (eventType === "token") {
          if (firstToken) {
            bubble.textContent = "";
            firstToken = false;
          }
          assistantText += data.text;
          bubble.textContent = assistantText;
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (eventType === "error") {
          bubble.textContent = `⚠ ${data.detail}`;
          bubble.style.color = "var(--danger)";
        }
      }
    }
  } catch (e) {
    bubble.textContent = `⚠ ${e.message}`;
  } finally {
    sendBtn.disabled = false;
    if (assistantText) history.push({ role: "assistant", content: assistantText });
  }
}

formEl.addEventListener("submit", (e) => {
  e.preventDefault();
  const message = inputEl.value.trim();
  if (!message) return;
  inputEl.value = "";
  inputEl.style.height = "auto";
  sendMessage(message);
});

inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    formEl.requestSubmit();
  }
});

inputEl.addEventListener("input", () => {
  inputEl.style.height = "auto";
  inputEl.style.height = `${Math.min(inputEl.scrollHeight, 160)}px`;
});

refreshDocuments();
