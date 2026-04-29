/* ═══════════════════════════════════════════════════
   HabitTrack – script.js v2
   Pages: Home | Insights | NLP Details
═══════════════════════════════════════════════════ */
'use strict';

// ── State ─────────────────────────────────────────
let analysisCount = parseInt(localStorage.getItem('ht_count')  || '0');
let streakCount   = parseInt(localStorage.getItem('ht_streak') || '0');
let lastNlpData   = null;           // stores last /analyze response
let timelineData  = [];             // in-memory log for today's timeline

// Mood colour map (matches emotion_tag from backend)
const MOOD_COLORS = {
  low_energy:   '#7c3aed',
  stressed:     '#dc2626',
  sad:          '#9333ea',
  happy:        '#059669',
  fitness:      '#2563eb',
  angry:        '#be123c',
  social:       '#db2777',
  nutrition:    '#d97706',
  sleep:        '#6d28d9',
  productivity: '#065f46',
  motivation:   '#ea580c',
  mindfulness:  '#0891b2',
  general:      '#6b7280',
};

const MOOD_WIDTHS = {
  low_energy: 35, stressed: 25, sad: 30, happy: 90,
  fitness: 80, angry: 20, social: 70, nutrition: 60,
  sleep: 45, productivity: 75, motivation: 85,
  mindfulness: 65, general: 50,
};

// Sample text map
const SAMPLES = {
  '😴 Tired & stressed':
    'I am feeling really tired and stressed today. Work deadlines are piling up and I haven\'t been sleeping well at all. I feel mentally drained and completely overwhelmed.',
  '🏋️ Gym day':
    'I had an amazing workout at the gym today. I did strength training and cardio. I feel energized and motivated to keep up with my fitness routine.',
  '😊 Happy & motivated':
    'I am feeling happy and motivated today! I met with some great friends and had a wonderful time. I want to set new personal goals and achieve amazing things.',
  '😢 Feeling sad':
    'I am feeling sad and lonely lately. I have been feeling depressed and unmotivated. I miss my family and feel a bit hopeless about the future.',
};

// ── Init ──────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  setTodayLabel();
  initTextarea();
  initMobileSidebar();
  observeCards();
  updateCounterDisplays();

  // Auto-load insights data
  loadHistory();
});

// ── Page switching ────────────────────────────────
function showPage(name, navEl) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

  const page = document.getElementById('page-' + name);
  if (page) page.classList.add('active');
  if (navEl) navEl.classList.add('active');

  if (name === 'insights') {
    renderInsights();
  }

  // scroll top
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ── Today label ───────────────────────────────────
function setTodayLabel() {
  const el = document.getElementById('todayDateLabel');
  if (!el) return;
  el.textContent = new Date().toLocaleDateString('en-GB', {
    weekday: 'long', day: 'numeric', month: 'long', year: 'numeric'
  });
}

// ── Textarea ──────────────────────────────────────
function initTextarea() {
  const ta = document.getElementById('userInput');
  const cc = document.getElementById('charCount');
  if (!ta) return;

  ta.addEventListener('input', () => {
    cc.textContent = ta.value.length;
    cc.style.color = ta.value.length > 900 ? '#ef4444' : '';
  });
  ta.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyzeText();
  });
}

// ── Sample chips ──────────────────────────────────
function fillSample(chip) {
  const raw = chip.textContent.replace(/&amp;/g, '&').trim();
  const text = SAMPLES[raw];
  if (!text) return;
  const ta = document.getElementById('userInput');
  ta.value = text;
  document.getElementById('charCount').textContent = text.length;
  ta.focus();
}

// ── Mobile sidebar ────────────────────────────────
function initMobileSidebar() {
  const btn     = document.getElementById('hamburger');
  const sidebar = document.getElementById('sidebar');
  if (!btn) return;
  btn.addEventListener('click', () => sidebar.classList.toggle('open'));
  document.addEventListener('click', e => {
    if (!sidebar.contains(e.target) && !btn.contains(e.target))
      sidebar.classList.remove('open');
  });
}

// ── Card observe animations ───────────────────────
function observeCards() {
  const obs = new IntersectionObserver(entries => {
    entries.forEach((en, i) => {
      if (en.isIntersecting) {
        setTimeout(() => en.target.classList.add('visible'), i * 90);
        obs.unobserve(en.target);
      }
    });
  }, { threshold: 0.08 });
  document.querySelectorAll('.card-animate').forEach(c => obs.observe(c));
}

// ── Counter display ───────────────────────────────
function updateCounterDisplays() {
  animateNumber(document.getElementById('analysisCount'), 0, analysisCount, 900);
  animateNumber(document.getElementById('streakCount'), 0, streakCount, 900);
}

function animateNumber(el, from, to, duration) {
  if (!el) return;
  const start = performance.now();
  const tick = now => {
    const p = Math.min((now - start) / duration, 1);
    el.textContent = Math.round(from + (to - from) * (1 - Math.pow(1 - p, 3)));
    if (p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ══════════════════════════════════════════════════
//  CORE ANALYSIS
// ══════════════════════════════════════════════════
async function analyzeText() {
  const text = document.getElementById('userInput').value.trim();
  if (!text) { showToast('Please enter some text first.', 'error'); return; }
  if (text.length < 5) { showToast('Text too short — please write a bit more.', 'error'); return; }

  const btn = document.getElementById('analyzeBtn');
  btn.disabled = true;
  btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i><span>Analysing…</span>';
  showLoader(true);

  // Hide previous suggestions
  document.getElementById('suggestionsSection').classList.add('hidden');

  try {
    const res = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });

    if (res.status === 401) {
      showToast('Session expired. Redirecting…', 'error');
      setTimeout(() => window.location.href = '/login', 1500);
      return;
    }
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Analysis failed');
    }

    const data = await res.json();
    lastNlpData = data;

    // 1. Show suggestions below input
    renderSuggestions(data.suggestions);

    // 2. Add to timeline
    addTimelineEntry(text, data.suggestions);

    // 3. Populate NLP details page (hidden)
    populateNlpPage(data);

    // 4. Update counters
    analysisCount++;
    if (analysisCount === 1) { streakCount = 1; localStorage.setItem('ht_streak', '1'); }
    localStorage.setItem('ht_count', analysisCount);
    animateNumber(document.getElementById('analysisCount'), analysisCount - 1, analysisCount, 500);

    // 5. Persist for insights comparison
    persistEntry(text, data.suggestions);

    showToast('Analysis complete! ✨', 'success');
    loadHistory();

  } catch (err) {
    showToast('Error: ' + err.message, 'error');
  } finally {
    showLoader(false);
    btn.disabled = false;
    btn.innerHTML = '<i class="fas fa-magic"></i><span>Analyse My Day</span><div class="btn-shimmer"></div>';
  }
}

// ══════════════════════════════════════════════════
//  SUGGESTIONS  (below input box)
// ══════════════════════════════════════════════════
function renderSuggestions(groups) {
  const section = document.getElementById('suggestionsSection');
  const out     = document.getElementById('suggestionsOutput');

  if (!groups || !groups.length) {
    section.classList.add('hidden');
    return;
  }

  out.innerHTML = groups.map(g => {
    const tag = (g.emotion_tag || 'general').replace(/_/g, ' ');
    const kw  = g.matched_keywords && g.matched_keywords.length
      ? ` · ${g.matched_keywords.slice(0, 4).join(', ')}` : '';
    const items = g.suggestions.map((s, i) =>
      `<div class="suggestion-item" style="animation-delay:${i * 0.07}s">${esc(s)}</div>`
    ).join('');
    return `
      <div class="suggestion-group">
        <div class="suggestion-group-tag"><i class="fas fa-tag"></i> ${esc(tag)}${esc(kw)}</div>
        <div class="suggestion-items">${items}</div>
      </div>`;
  }).join('');

  section.classList.remove('hidden');
  section.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ══════════════════════════════════════════════════
//  VERTICAL TIMELINE
// ══════════════════════════════════════════════════
function addTimelineEntry(text, suggestions) {
  const now  = new Date();
  const time = now.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
  const date = now.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });

  const primaryMood = suggestions && suggestions.length ? suggestions[0].emotion_tag : 'general';
  const tags = suggestions ? suggestions.map(g => g.emotion_tag.replace(/_/g, ' ')) : [];

  timelineData.unshift({ time, date, text, primaryMood, tags });
  renderTimeline();
}

function renderTimeline() {
  const wrap = document.getElementById('timeline');
  if (!timelineData.length) {
    wrap.innerHTML = `<div class="timeline-empty"><i class="fas fa-seedling"></i><p>Your activity log will appear here after your first check-in today.</p></div>`;
    return;
  }

  wrap.innerHTML = timelineData.map((entry, i) => {
    const moodClass = 'mood-' + (entry.primaryMood || 'general').replace(/_/g, '-');
    const tagHtml = entry.tags.map(t =>
      `<span class="timeline-tag">${esc(t)}</span>`).join('');
    return `
      <div class="timeline-entry" style="animation-delay:${i * 0.08}s">
        <div class="timeline-dot"></div>
        <div class="timeline-card">
          <div class="timeline-meta">
            <span class="timeline-time"><i class="fas fa-clock" style="margin-right:4px;opacity:.6"></i>${esc(entry.time)}</span>
            <span class="timeline-date">${esc(entry.date)}</span>
            <span class="timeline-mood-chip ${moodClass}">${esc((entry.primaryMood||'general').replace(/_/g,' '))}</span>
          </div>
          <div class="timeline-text">${esc(entry.text)}</div>
          ${tagHtml ? `<div class="timeline-tags">${tagHtml}</div>` : ''}
        </div>
      </div>`;
  }).join('');
}

// ══════════════════════════════════════════════════
//  PERSIST + INSIGHTS
// ══════════════════════════════════════════════════
function persistEntry(text, suggestions) {
  const key     = 'ht_entries';
  const entries = JSON.parse(localStorage.getItem(key) || '[]');
  const now     = new Date();
  entries.unshift({
    timestamp:   now.toISOString(),
    dateStr:     now.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }),
    text,
    moods:       suggestions ? suggestions.map(g => g.emotion_tag) : ['general'],
    cats:        suggestions ? suggestions.map(g => g.emotion_tag.replace(/_/g,' ')) : ['general'],
  });
  // keep last 200
  localStorage.setItem(key, JSON.stringify(entries.slice(0, 200)));
}

function getTodayStr() {
  return new Date().toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
}

function getYesterdayStr() {
  const d = new Date();
  d.setDate(d.getDate() - 1);
  return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
}

function renderInsights() {
  const entries   = JSON.parse(localStorage.getItem('ht_entries') || '[]');
  const todayStr  = getTodayStr();
  const yestStr   = getYesterdayStr();
  const todayEnt  = entries.filter(e => e.dateStr === todayStr);
  const yestEnt   = entries.filter(e => e.dateStr === yestStr);

  // Compare banner
  renderCompare(todayEnt, yestEnt, todayStr, yestStr);

  // Mood timeline (last 8 entries)
  renderMoodTimeline(entries.slice(0, 8));

  // Category breakdown (all entries)
  renderCatBreakdown(entries);

  // Re-trigger card animations
  setTimeout(() => {
    document.querySelectorAll('#page-insights .card-animate').forEach((c, i) => {
      setTimeout(() => c.classList.add('visible'), i * 100);
    });
  }, 50);
}

function renderCompare(todayEnt, yestEnt, todayStr, yestStr) {
  const primaryMood = arr => arr.length ? arr[0].moods[0] || 'general' : null;
  const allCats     = arr => [...new Set(arr.flatMap(e => e.cats))];

  // Today
  document.getElementById('cmpTodayDate').textContent = todayStr;
  const tm = primaryMood(todayEnt);
  const tmEl = document.getElementById('cmpTodayMood');
  tmEl.textContent = tm ? tm.replace(/_/g, ' ') : 'No data yet';
  tmEl.style.background = tm ? (MOOD_COLORS[tm] || '#2563eb') : '#94a3b8';

  const tcats = allCats(todayEnt);
  document.getElementById('cmpTodayCats').innerHTML =
    tcats.length ? tcats.map(c => `<span class="cmp-cat">${esc(c)}</span>`).join('') :
    '<span style="font-size:12px;color:#94a3b8">No categories yet</span>';

  // Yesterday
  document.getElementById('cmpPrevDate').textContent = yestStr;
  const pm = primaryMood(yestEnt);
  const pmEl = document.getElementById('cmpPrevMood');
  pmEl.textContent = pm ? pm.replace(/_/g, ' ') : 'No data';
  pmEl.style.background = pm ? (MOOD_COLORS[pm] || '#0891b2') : '#94a3b8';

  const pcats = allCats(yestEnt);
  document.getElementById('cmpPrevCats').innerHTML =
    pcats.length ? pcats.map(c => `<span class="cmp-cat">${esc(c)}</span>`).join('') :
    '<span style="font-size:12px;color:#94a3b8">No data for yesterday</span>';
}

function renderMoodTimeline(entries) {
  const el = document.getElementById('moodTimeline');
  if (!entries.length) {
    el.innerHTML = '<p class="empty-state">Run some analyses to see your mood journey.</p>';
    return;
  }
  el.innerHTML = entries.map((e, i) => {
    const mood  = e.moods[0] || 'general';
    const color = MOOD_COLORS[mood] || '#6b7280';
    const width = MOOD_WIDTHS[mood] || 50;
    const time  = new Date(e.timestamp).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
    const date  = e.dateStr;
    return `
      <div class="mood-row" style="animation-delay:${i * 0.07}s">
        <span class="mood-row-time">${esc(time)}<br><span style="font-size:10px;color:#94a3b8">${esc(date)}</span></span>
        <div class="mood-row-bar-wrap">
          <div class="mood-row-bar" style="width:${width}%;background:linear-gradient(90deg,${color},${color}99)">
            <span class="mood-row-label">${esc(mood.replace(/_/g,' '))}</span>
          </div>
        </div>
      </div>`;
  }).join('');
}

function renderCatBreakdown(entries) {
  const el = document.getElementById('catBreakdown');
  const freq = {};
  entries.forEach(e => e.cats.forEach(c => { freq[c] = (freq[c]||0) + 1; }));
  const sorted = Object.entries(freq).sort((a,b) => b[1]-a[1]).slice(0, 8);
  if (!sorted.length) {
    el.innerHTML = '<p class="empty-state">No category data yet.</p>';
    return;
  }
  const max = sorted[0][1];
  el.innerHTML = sorted.map(([cat, count], i) => {
    const pct = Math.round((count / max) * 100);
    return `
      <div class="cat-row" style="animation-delay:${i * 0.07}s">
        <span class="cat-name">${esc(cat)}</span>
        <div class="cat-bar-wrap">
          <div class="cat-bar" style="width:${pct}%"></div>
        </div>
        <span class="cat-count">${count}</span>
      </div>`;
  }).join('');
}

// ══════════════════════════════════════════════════
//  NLP DETAILS PAGE
// ══════════════════════════════════════════════════
function populateNlpPage(data) {
  document.getElementById('nlpEmptyState').classList.add('hidden');
  document.getElementById('nlpWrapper').classList.remove('hidden');

  document.getElementById('nlpSourceText').textContent = data.original_text || '';

  renderTokens(data.tokens);
  renderPOS(data.pos_tags);
  renderNER(data.entities);
  renderWSD(data.wsd);
  renderDeps(data.dependencies);
}

function switchNlpTab(name, btn) {
  document.querySelectorAll('.nlp-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.nlp-panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  const panel = document.getElementById('tab-' + name);
  if (panel) panel.classList.add('active');
}

function renderTokens(tokens) {
  const el = document.getElementById('tokensOutput');
  if (!tokens || !tokens.length) { el.innerHTML = '<p class="empty-state">No tokens found.</p>'; return; }
  el.innerHTML = tokens.map((t, i) =>
    `<span class="token-tag" style="animation-delay:${i * 0.04}s">${esc(t)}</span>`).join('');
}

function renderPOS(tags) {
  const el = document.getElementById('posOutput');
  if (!tags || !tags.length) { el.innerHTML = '<p class="empty-state">No POS tags available.</p>'; return; }
  el.innerHTML = tags.map((t, i) =>
    `<div class="pos-tag" style="animation-delay:${i * 0.04}s">
       <span class="pos-word">${esc(t.word)}</span>
       <span class="pos-label">${esc(t.tag)}</span>
     </div>`).join('');
}

function renderNER(entities) {
  const el = document.getElementById('nerOutput');
  if (!entities || !entities.length) { el.innerHTML = '<p class="empty-state">No named entities detected.</p>'; return; }
  el.innerHTML = entities.map((e, i) =>
    `<div class="ner-tag ner-${esc(e.label)}" style="animation-delay:${i * 0.06}s">
       <span class="ner-text">${esc(e.text)}</span>
       <span class="ner-label">${esc(e.label)}</span>
     </div>`).join('');
}

function renderWSD(results) {
  const el = document.getElementById('wsdOutput');
  if (!results || !results.length) { el.innerHTML = '<p class="empty-state">No ambiguous words detected.</p>'; return; }
  el.innerHTML = results.map((w, i) =>
    `<div class="wsd-item" style="animation-delay:${i * 0.08}s">
       <div class="wsd-word">${esc(w.word)}</div>
       <div class="wsd-sense"><i class="fas fa-arrow-right" style="font-size:10px;color:var(--accent-2);margin-right:5px"></i>${esc(w.sense)}</div>
       <div class="wsd-def">${esc(w.definition)}</div>
     </div>`).join('');
}

function renderDeps(deps) {
  const el = document.getElementById('depOutput');
  if (!deps || !deps.length) { el.innerHTML = '<p class="empty-state">No dependency structure available.</p>'; return; }
  const rows = deps.map(d =>
    `<tr>
       <td><strong>${esc(d.word)}</strong></td>
       <td><code style="font-size:11px;color:var(--teal)">${esc(d.pos)}</code></td>
       <td><span class="dep-badge dep-${esc(d.dep)}">${esc(d.dep)}</span></td>
       <td>${esc(d.head)}</td>
     </tr>`).join('');
  el.innerHTML = `
    <table class="dep-table">
      <thead><tr><th>Word</th><th>POS</th><th>Relation</th><th>Head</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ══════════════════════════════════════════════════
//  HISTORY (Insights page list)
// ══════════════════════════════════════════════════
async function loadHistory() {
  const el = document.getElementById('historyList');
  if (!el) return;
  try {
    const res = await fetch('/history');
    if (!res.ok) return;
    const data = await res.json();

    if (!data.length) {
      el.innerHTML = `<div class="history-empty"><i class="fas fa-inbox"></i><p>No history yet.</p></div>`;
      return;
    }
    el.innerHTML = data.map((item, i) => `
      <div class="history-item" style="animation-delay:${i * 0.06}s">
        <div class="history-item-header">
          <div class="history-text">${esc(item.text)}</div>
          <span class="history-time"><i class="fas fa-clock" style="margin-right:3px"></i>${esc(item.timestamp)}</span>
        </div>
        ${item.suggestions
          ? `<div class="history-suggestions"><i class="fas fa-lightbulb" style="color:var(--gold);margin-right:5px"></i>${esc(item.suggestions)}</div>`
          : ''}
      </div>`).join('');
  } catch { /* silent */ }
}

// ══════════════════════════════════════════════════
//  UI HELPERS
// ══════════════════════════════════════════════════
function showLoader(show) {
  document.getElementById('loadingOverlay').classList.toggle('active', show);
}

function showToast(msg, type = '') {
  const toast = document.getElementById('toast');
  toast.textContent = msg;
  toast.className = 'toast show' + (type ? ' ' + type : '');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => toast.classList.remove('show'), 3200);
}

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}