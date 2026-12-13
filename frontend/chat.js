// ========= 模型选择 =========
// 注意：Flask LoRA (8081) 已废弃，现在全部走 llama-server (8080)
// LoRA adapter 通过 --lora 参数动态加载到 8080 上
const MODEL_ENDPOINTS = {
  base: 'http://localhost:8080/v1/chat/completions',   // 基座 Q4_K_M + LoRA adapter
};
const MODEL_LABELS = {
  base: '✨ Q4_K_M + LoRA (8080)',
};

// 如果有"双实例对比"需求，再起一个纯基座 llama-server 到 8082:
//   llama-server -m ...Q4_K_M.gguf --reasoning off -p 8082
// 然后在这里加: compare: 'http://localhost:8082/v1/chat/completions'

function getAPIUrl() {
  const sel = document.getElementById('model-select');
  return MODEL_ENDPOINTS[sel.value] || MODEL_ENDPOINTS.base;
}
function getCurrentLabel() {
  const sel = document.getElementById('model-select');
  return MODEL_LABELS[sel.value] || MODEL_LABELS.base;
}

// 模型切换时清空对话
document.getElementById('model-select').addEventListener('change', () => {
  chatHistory = [];
  document.getElementById('message-list').innerHTML = '';
  document.querySelector('.header-title span:last-child').textContent = 
    `已连接 · ${getCurrentLabel()}`;
  renderMessage('assistant', 
    `🔄 已切换到 **${getCurrentLabel()}**\n对话已清空，开始新的对比体验吧！`);
});

// 对话上下文
let chatHistory = [];

// ========= 主题切换 =========
const themeToggle = document.getElementById('theme-toggle');
if (localStorage.getItem('theme') === 'dark' || 
    (!localStorage.getItem('theme') && window.matchMedia('(prefers-color-scheme: dark)').matches)) {
  document.documentElement.classList.add('dark');
}
themeToggle.addEventListener('click', () => {
  document.documentElement.classList.toggle('dark');
  localStorage.setItem('theme', document.documentElement.classList.contains('dark') ? 'dark' : 'light');
});

// ========= Temperature 滑块 =========
const tempSlider = document.getElementById('temperature');
const tempVal = document.getElementById('temperature-val');
tempSlider.addEventListener('input', () => {
  tempVal.textContent = tempSlider.value;
});

// ========= 清空对话 =========
document.getElementById('clear-btn').addEventListener('click', () => {
  chatHistory = [];
  document.getElementById('message-list').innerHTML = '';
  renderMessage('assistant', '对话已清空，开始新的对话吧！');
});

// ========= 简易 Markdown 渲染 =========
// 支持: **粗体**、*斜体*、`行内代码`、```代码块```、列表 - 1. 2.、换行
function simpleMarkdown(text) {
  if (!text) return '';
  // 先保护代码块 ```...``` 不被 Markdown 处理
  const codeBlocks = [];
  text = text.replace(/```([\s\S]*?)```/g, (_, code) => {
    codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
    return `\x00CODE${codeBlocks.length - 1}\x00`;
  });
  return text
    .replace(/`([^`]+)`/g, '<code>$1</code>')      // `行内代码`
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>') // **粗体**
    .replace(/\*(?!\s)(.+?)\*/g, '<em>$1</em>')     // *斜体* (排除 "* 列表")
    .replace(/^\s*[-*]\s+/gm, '• ')                 // - / * 无序列表 → •
    .replace(/^\s*(\d+)\.\s+/gm, '$1. ')            // 1. 有序列表 (留原样)
    .replace(/\n/g, '<br>')
    .replace(/\x00CODE(\d+)\x00/g, (_, i) => codeBlocks[i]);
}

// ========= 渲染消息 =========
function renderMessage(role, content) {
  const messageList = document.getElementById('message-list');
  const messageElement = document.createElement('div');
  messageElement.className = `message ${role}`;

  // 头像
  const avatar = document.createElement('div');
  avatar.className = `avatar avatar-${role === 'user' ? 'user' : 'ai'}`;
  if (role === 'ai') {
    avatar.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 2a10 10 0 100 20 10 10 0 000-20z"/><path d="M8 12h8M12 8v8"/>
    </svg>`;
  } else {
    avatar.textContent = '我';
  }

  // 气泡
  const wrap = document.createElement('div');
  wrap.className = 'bubble-wrap';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  
  bubble.innerHTML = simpleMarkdown(content);
  
  // KaTeX 渲染 LaTeX 公式（$$...$$ 行内 + $...$ 块级）
  if (window.renderMathInElement) {
    try {
      window.renderMathInElement(bubble, {
        delimiters: [
          {left: '$$', right: '$$', display: true},
          {left: '$', right: '$', display: false},
        ],
        throwOnError: false,
      });
    } catch(e) { /* KaTeX 还没加载好 */ }
  }
  
  wrap.appendChild(bubble);
  messageElement.appendChild(avatar);
  messageElement.appendChild(wrap);
  messageList.appendChild(messageElement);
  messageList.scrollTop = messageList.scrollHeight;
  return { messageElement, bubble };
}

// ========= 设置/清除思考中状态 =========
function setThinking(on) {
  const composer = document.querySelector('.composer');
  const input = document.getElementById('user-input');
  const sendBtn = document.getElementById('send-btn');

  if (on) {
    composer.classList.add('thinking');
    input.disabled = true;
    input.blur();
    sendBtn.disabled = true;
  } else {
    composer.classList.remove('thinking');
    input.disabled = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

// ========= 发送消息 =========
async function sendMessage() {
  const userInput = document.getElementById('user-input').value.trim();
  if (!userInput) return;

  chatHistory.push({ role: 'user', content: userInput });
  renderMessage('user', userInput);
  document.getElementById('user-input').value = '';

  // 思考中状态：禁用输入 + 动效
  setThinking(true);

  // 创建骨架屏思考气泡 + 标题 + 实时计时
  const { messageElement: aiMsg, bubble: aiBubble } = renderMessage('assistant', '');
  aiMsg.classList.add('thinking');
  aiBubble.innerHTML = `
    <div class="thinking-head">
      <span class="thinking-title">AI 正在思考中…</span>
      <span class="thinking-timer">⏱️ <span class="timer-num">0.0</span>s</span>
    </div>
    <div class="skeleton">
      <span class="sk-row sk-row-1"></span>
      <span class="sk-row sk-row-2"></span>
      <span class="sk-row sk-row-3"></span>
    </div>`;

  // 启动实时计时器（每 100ms 刷新）
  const timerEl = aiBubble.querySelector('.timer-num');
  const tsStart = Date.now();
  const timerId = setInterval(() => {
    if (timerEl) timerEl.textContent = ((Date.now() - tsStart) / 1000).toFixed(1);
  }, 100);

  const apiUrl = getAPIUrl();
  const isLora = apiUrl.includes(':8081');
  const t0 = Date.now();

  try {
    const response = await fetch(apiUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'default',
        messages: [
          { role: 'system', content: '你是 Qwen3.5-0.8B，直接回答问题，不要输出思考过程或 reasoning。' },
          ...chatHistory,
        ],
        temperature: parseFloat(tempSlider.value),
        max_tokens: parseInt(document.getElementById('max-tokens').value),
        stream: false,
      }),
    });

    if (!response.ok) {
      const errText = await response.text();
      throw new Error(`HTTP ${response.status}: ${errText.slice(0, 100)}`);
    }

    const data = await response.json();
    const msg = data.choices?.[0]?.message || {};
    // 优先 content；如果模型只吐思考过程（LoRA 训练特征），用 reasoning_content
    let aiResponse = msg.content?.trim() || msg.reasoning_content?.trim() || '(无内容)';
    const elapsed = ((Date.now() - t0) / 1000).toFixed(1);

    // 移除思考中 class，渲染真实回答
    aiMsg.classList.remove('thinking');
    aiBubble.innerHTML = simpleMarkdown(aiResponse) + `<br><br><span style="color:#888;font-size:11px">⏱️ ${elapsed}s · ${getCurrentLabel()}</span>`;

    // KaTeX 重新渲染
    if (window.renderMathInElement) {
      try {
        window.renderMathInElement(aiBubble, {
          delimiters: [
            {left: '$$', right: '$$', display: true},
            {left: '$', right: '$', display: false},
          ],
          throwOnError: false,
        });
      } catch(e) {}
    }

    chatHistory.push({ role: 'assistant', content: aiResponse });
  } catch (error) {
    aiMsg.classList.remove('thinking');
    aiBubble.innerHTML = `❌ ${error.message}<br><br><span style="color:#888;font-size:11px">
      请确认 ${isLora ? 'LoRA 服务(8081)' : 'llama-server(8080)'} 正在运行`;
    aiBubble.style.color = '#ef4444';
  } finally {
    clearInterval(timerId);
    setThinking(false);
    document.getElementById('message-list').scrollTop = document.getElementById('message-list').scrollHeight;
  }
}

// ========= 事件绑定 =========
document.getElementById('send-btn').addEventListener('click', sendMessage);
document.getElementById('user-input').addEventListener('keypress', (e) => {
  if (e.key === 'Enter') sendMessage();
});

// ========= 初始化 =========
renderMessage('assistant', 
  '👋 欢迎体验 Qwen3.5 微调前后对比！\n\n' +
  '📌 **左侧下拉框**可以切换：\n' +
  '   • 🔹 基座 Q4_K_M — llama-server GGUF 量化版\n' +
  '   • ✨ LoRA 微调后 — PEFT adapter (1 epoch, 500 samples)\n\n' +
  '💡 **体验建议**：用相同问题分别问两个模型，观察回答差异\n' +
  '   试试这些：\n' +
  '   1. "介绍一下你自己"\n' +
  '   2. "水的沸点随海拔怎么变？"\n' +
  '   3. "什么是 LoRA 微调？"');
