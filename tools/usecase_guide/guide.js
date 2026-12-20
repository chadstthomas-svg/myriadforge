/* MyriadForge use-case guide — tabs, copy buttons, search, mobile menu.
 *
 * Vanilla, dependency-free; inlined into every generated page. Progressively
 * enhances markup that is fully readable with scripting disabled.
 */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  /* ---- tab groups: a [data-tabs] list of buttons, each pointing at a panel -- */
  const moveSelection = (list) => {
    const selection = $('.selection', list);
    const active = $('button[aria-selected="true"]', list);
    if (!selection || !active) return;
    selection.style.left = `${active.offsetLeft}px`;
    selection.style.width = `${active.offsetWidth}px`;
  };

  const activate = (list, button) => {
    $$('button', list).forEach((other) => {
      const on = other === button;
      other.setAttribute('aria-selected', on ? 'true' : 'false');
      other.tabIndex = on ? 0 : -1;
      const panel = document.getElementById(other.dataset.panel);
      if (panel) panel.hidden = !on;
    });
    moveSelection(list);
  };

  $$('[data-tabs]').forEach((list) => {
    const buttons = $$('button', list);
    activate(list, buttons.find((b) => b.getAttribute('aria-selected') === 'true') || buttons[0]);
    buttons.forEach((button, index) => {
      button.addEventListener('click', () => activate(list, button));
      button.addEventListener('keydown', (event) => {
        let next = null;
        if (event.key === 'ArrowRight') next = (index + 1) % buttons.length;
        else if (event.key === 'ArrowLeft') next = (index + buttons.length - 1) % buttons.length;
        else if (event.key === 'Home') next = 0;
        else if (event.key === 'End') next = buttons.length - 1;
        if (next === null) return;
        event.preventDefault();
        buttons[next].focus();
        activate(list, buttons[next]);
      });
    });
  });

  const resync = () => $$('[data-tabs]').forEach(moveSelection);
  window.addEventListener('resize', resync);
  if (document.fonts) {
    document.fonts.ready.then(resync);
    document.fonts.addEventListener('loadingdone', resync);
  }

  /* ---- copy buttons: the visible code panel of an editor ------------------- */
  const copyText = async (text, button) => {
    try {
      await navigator.clipboard.writeText(text);
      const label = button.textContent;
      button.textContent = 'Copied';
      button.classList.add('copied');
      setTimeout(() => { button.textContent = label; button.classList.remove('copied'); }, 1500);
    } catch (error) {
      button.textContent = 'Press Ctrl+C';
    }
  };
  $$('[data-copy]').forEach((button) => {
    button.addEventListener('click', () => {
      const scope = button.closest('.editor') || button.parentElement;
      const panel = $('.code-panel:not([hidden]) pre', scope) || $('pre', scope);
      if (panel) copyText(panel.textContent, button);
    });
  });

  /* ---- statement toggle: NCS2 <-> NCS1 real-time factor ------------------- */
  $$('[data-toggle-word]').forEach((button) => {
    const widthBox = $('[data-word-width]', button.closest('.statement'));
    const word = $('[data-word]', button.closest('.statement'));
    if (!widthBox || !word) return;
    const states = JSON.parse(button.dataset.toggleWord);
    const paint = () => {
      const state = states[button.getAttribute('aria-pressed') === 'true' ? 0 : 1];
      word.textContent = state.word;
      widthBox.style.width = `${Math.round(word.getBoundingClientRect().width)}px`;
      const caption = $('[data-caption]', button.closest('.statement'));
      if (caption) caption.textContent = state.caption;
    };
    button.addEventListener('click', () => {
      button.setAttribute('aria-pressed', button.getAttribute('aria-pressed') === 'true' ? 'false' : 'true');
      button.classList.toggle('is-enabled');
      paint();
    });
    if (document.fonts) document.fonts.ready.then(paint);
    paint();
  });

  /* ---- search modal -------------------------------------------------------- */
  const overlay = $('[data-search]');
  if (overlay) {
    const input = $('input', overlay);
    const results = $('[data-search-results]', overlay);
    const index = JSON.parse($('[data-search-index]').textContent);
    let selected = 0;
    let matches = [];

    const render = () => {
      const query = input.value.trim().toLowerCase();
      matches = index.filter((item) => `${item.title} ${item.text} ${item.keywords}`.toLowerCase().includes(query));
      selected = Math.min(selected, Math.max(matches.length - 1, 0));
      if (!matches.length) {
        results.innerHTML = '';
        const empty = document.createElement('div');
        empty.className = 'search-empty';
        empty.textContent = `No use cases match “${input.value.trim()}”.`;
        results.appendChild(empty);
        return;
      }
      let lastGroup = null;
      results.innerHTML = '';
      matches.forEach((item, i) => {
        if (item.group !== lastGroup) {
          lastGroup = item.group;
          const group = document.createElement('div');
          group.className = 'result-group';
          group.textContent = item.group;
          results.appendChild(group);
        }
        const link = document.createElement('a');
        link.href = item.href;
        link.dataset.index = String(i);
        if (i === selected) link.classList.add('selected');
        const title = document.createElement('span');
        title.textContent = item.title;
        const detail = document.createElement('small');
        detail.textContent = item.text;
        link.append(title, detail);
        link.addEventListener('mouseenter', () => { selected = i; paintSelection(); });
        results.appendChild(link);
      });
    };
    const paintSelection = () => $$('a', results).forEach((link, i) => link.classList.toggle('selected', i === selected));
    const open = () => { overlay.hidden = false; input.value = ''; selected = 0; render(); input.focus(); };
    const close = () => { overlay.hidden = true; };
    const toggle = () => { if (overlay.hidden) open(); else close(); };

    $$('[data-search-open]').forEach((button) => button.addEventListener('click', open));
    $$('[data-search-close]', overlay).forEach((button) => button.addEventListener('click', close));
    overlay.addEventListener('mousedown', (event) => { if (event.target === overlay) close(); });
    input.addEventListener('input', () => { selected = 0; render(); });
    input.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowDown') { event.preventDefault(); selected = (selected + 1) % Math.max(matches.length, 1); paintSelection(); }
      else if (event.key === 'ArrowUp') { event.preventDefault(); selected = (selected + matches.length - 1) % Math.max(matches.length, 1); paintSelection(); }
      else if (event.key === 'Enter') { event.preventDefault(); if (matches[selected]) window.location.href = matches[selected].href; }
    });
    document.addEventListener('keydown', (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') { event.preventDefault(); toggle(); }
      else if (event.key === 'Escape') { close(); closeMenu(); }
    });
  }

  /* ---- mobile menu --------------------------------------------------------- */
  const menu = $('[data-menu]');
  const closeMenu = () => { if (menu) { menu.classList.remove('shown'); menu.setAttribute('aria-hidden', 'true'); } };
  if (menu) {
    $$('[data-menu-open]').forEach((button) => button.addEventListener('click', () => { menu.classList.add('shown'); menu.setAttribute('aria-hidden', 'false'); }));
    $$('[data-menu-close], a', menu).forEach((button) => button.addEventListener('click', closeMenu));
  }

  /* ---- footer clone box ---------------------------------------------------- */
  $$('[data-copy-clone]').forEach((button) => {
    button.addEventListener('click', () => {
      const pre = $('pre', button.closest('.clone'));
      if (pre) copyText(pre.textContent, button);
    });
  });
})();
