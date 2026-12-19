const chat = document.getElementById("chat");
const form = document.getElementById("chat-form");
const input = document.getElementById("input");
const sendButton = document.getElementById("send");

// One id per page load = one chat. Refreshing the page starts a new chat.
const sessionId =
  typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `session-${Date.now()}-${Math.random().toString(36).slice(2)}`;

function addMessage(text, who) {
  const div = document.createElement("div");
  div.className = `msg ${who}`;
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

async function sendMessage(event) {
  event.preventDefault();

  const message = input.value.trim();
  if (!message || sendButton.disabled) return;

  addMessage(message, "user");
  input.value = "";
  sendButton.disabled = true;

  const reply = addMessage("Thinking...", "bot");

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId }),
    });

    if (!response.ok) {
      throw new Error(`Server error ${response.status}`);
    }

    const data = await response.json();
    reply.textContent = data.answer ?? "No answer returned.";
  } catch (error) {
    reply.classList.add("error");
    reply.textContent = `Error: ${error.message}`;
  } finally {
    sendButton.disabled = false;
    chat.scrollTop = chat.scrollHeight;
    input.focus();
  }
}

form.addEventListener("submit", sendMessage);
