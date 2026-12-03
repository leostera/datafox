// Copy buttons (agent onboarding prompt and install commands).
for (const button of document.querySelectorAll('[data-copy]')) {
  const toast = button.parentElement?.querySelector('.copy-toast');
  let timer;
  button.addEventListener('click', async () => {
    const text = button.dataset.copy;
    let copied = false;
    try {
      await navigator.clipboard.writeText(text);
      copied = true;
    } catch {
      const field = Object.assign(document.createElement('textarea'), { value: text });
      field.style.cssText = 'position:fixed;left:-9999px;opacity:0';
      document.body.append(field);
      field.select();
      copied = document.execCommand('copy');
      field.remove();
    }
    if (toast) {
      toast.textContent = copied
        ? button.dataset.toast || 'Copied'
        : 'Couldn’t copy. Please try again.';
      toast.hidden = false;
      clearTimeout(timer);
      timer = setTimeout(() => {
        toast.hidden = true;
      }, 2500);
    }
  });
}

// Install method switcher (cargo / Cargo.toml).
const installTabs = [...document.querySelectorAll('.install-tab')];
const installCmd = document.querySelector('.install-cmd');
const installCopy = document.querySelector('.install-copy');
for (const tab of installTabs) {
  tab.addEventListener('click', () => {
    for (const t of installTabs) t.setAttribute('aria-pressed', String(t === tab));
    const cmd = tab.dataset.installCmd;
    if (installCmd && cmd) installCmd.textContent = cmd;
    if (installCopy && cmd) installCopy.dataset.copy = cmd;
  });
}

// Walkthrough tabs beside the editor window. Arrow keys move between steps.
const tabs = [...document.querySelectorAll('.steps [role="tab"]')];
function showStep(tab) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute('aria-selected', String(on));
    t.tabIndex = on ? 0 : -1;
    const panel = document.getElementById(t.getAttribute('aria-controls'));
    if (panel) panel.hidden = !on;
  }
}
for (const tab of tabs) {
  tab.addEventListener('click', () => showStep(tab));
  tab.addEventListener('keydown', (e) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = tabs[(tabs.indexOf(tab) + step + tabs.length) % tabs.length];
    showStep(next);
    next.focus();
  });
}

// Benchmark bar chart mode toggle (16–20 threads / 1 thread / GPU vs CPU).
const modeButtons = [...document.querySelectorAll('.mode-btn')];
const modePanels = [...document.querySelectorAll('[data-mode-panel]')];
const modeTitles = [...document.querySelectorAll('[data-mode-title]')];
const modeSubs = [...document.querySelectorAll('[data-mode-sub]')];
for (const btn of modeButtons) {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.mode;
    const group = mode === 'gpu' ? 'gpu' : 'cpu';
    for (const b of modeButtons) b.setAttribute('aria-pressed', String(b === btn));
    for (const panel of modePanels) panel.hidden = panel.dataset.modePanel !== mode;
    for (const title of modeTitles) title.hidden = title.dataset.modeTitle !== group;
    for (const sub of modeSubs) sub.hidden = sub.dataset.modeSub !== group;
  });
}
