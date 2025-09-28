const chat = document.getElementById("chat");
const form = document.getElementById("inputForm");
const input = document.getElementById("questionInput");

function addMessage(text, who='bot') {
  const div = document.createElement('div');
  div.className = 'message ' + (who==='user' ? 'user' : 'bot');
  div.innerText = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if(!q) return;
  addMessage(q, 'user');
  input.value = '';
  addMessage("Thinking...", 'bot'); // temporary placeholder

  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({question: q, top_k: 5})
    });
    const data = await res.json();
    // remove last "Thinking..." message
    const msgs = chat.getElementsByClassName('message');
    if (msgs.length) {
      const last = msgs[msgs.length-1];
      if (last && last.innerText === "Thinking...") last.remove();
    }
    if (data.error) {
      addMessage("Error: " + data.error, 'bot');
    } else {
      addMessage(data.answer, 'bot');
      // Optionally show sources
      if (data.sources && data.sources.length) {
        const src = document.createElement('div');
        src.className = 'small';
        src.innerText = "Sources: " + data.sources.map(s => `#${s.index} (score:${s.score.toFixed(3)})`).join(', ');
        chat.appendChild(src);
      }
    }
  } catch (err) {
    console.error(err);
    // remove thinking placeholder
    const msgs = chat.getElementsByClassName('message');
    if (msgs.length) {
      const last = msgs[msgs.length-1];
      if (last && last.innerText === "Thinking...") last.remove();
    }
    addMessage("Network error. Is the backend running?", 'bot');
  }
});
