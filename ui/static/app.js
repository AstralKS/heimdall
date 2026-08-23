/* ui/static/app.js -- the whole client. Vanilla, no build step, no dependencies.
 *
 * ONE RULE SHAPES THIS FILE. A VLM verdict is never rendered without the crop strip it was generated
 * from. `tools/vlm_object_check.py` found that roughly half the model's stated reasons cite an object
 * that cannot be confirmed at CCTV resolution -- including a confident "orange phone" that is an
 * orange seat card -- so its prose is a pointer to evidence, not evidence. If a crop is missing, the
 * prose is withheld and the card says so (see `vlmBlock`). Its `confidence` is likewise labelled
 * self-reported, because every wrong positive in that audit scored 0.8-0.95.
 *
 * Two modes, one renderer:
 *   replay  (Demo) verdicts are cached; they reveal as the playhead reaches each event, so the page
 *                  reads like a live review without pretending to be one.
 *   live    (Test) verdicts stream over SSE as the GPU produces them.
 */

/* ------------------------------------------------------------------------------------- utilities */

const $ = (s, r = document) => r.querySelector(s);
const SEV = { high: 'high', med: 'med', low: 'low' };

function el(tag, cls, txt) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt != null) n.textContent = txt;
  return n;
}
const ts = s => (s == null ? '—' : `${Number(s).toFixed(1)}s`);
const pct = v => `${Math.round((Number(v) || 0) * 100)}%`;

/* ------------------------------------------------------------------------------------- one event */

function vlmBlock(ev, mode) {
  const box = el('div', 'vlm');
  if (!ev.reviewed || !ev.vlm) {
    box.appendChild(el('div', 'none', ev.skip_reason
      || 'not sent to the VLM — only the highest tier-1 confidence events are reviewed'));
    return box;
  }
  const v = ev.vlm;

  // The question FIRST. It is different for every pattern -- "yes" to GAZE_SHIFT_REPEATED means
  // "looking at someone else's monitor", "yes" to HAND_TO_HEAD means "concealing something at the
  // ear". A bare yes/no badge with no question attached reads as whatever the viewer already
  // suspected, which is the one thing this layer exists to prevent.
  if (v.question) box.appendChild(el('p', 'q', `Asked: ${v.question}`));

  const row = el('div', 'row');
  const a = String(v.answer || 'unclear').toLowerCase();
  const known = ['yes', 'no', 'unclear'].includes(a);
  row.appendChild(el('span', `ans ${known ? a : 'unclear'}`, known ? a : `? ${a}`));
  row.appendChild(el('span', 'sc',
    a === 'no' ? 'tier 1 not corroborated' : a === 'yes' ? 'tier 1 corroborated' : ''));
  row.appendChild(el('span', 'sc', `self-reported ${v.confidence ?? '—'}`));
  if (v.truncated) row.appendChild(el('span', 'sc', '· reply truncated'));
  box.appendChild(row);

  // The prose only exists alongside the pixels. No crop, no claim.
  if (!ev.crop) {
    box.appendChild(el('div', 'held',
      'crop unavailable — the model’s wording is withheld, since a verdict with no visible '
      + 'evidence cannot be checked'));
    return box;
  }
  if (v.visible) box.appendChild(el('p', 'vis', v.visible));
  if (v.reason && v.reason !== v.visible) box.appendChild(el('p', 'rea', v.reason));
  return box;
}

function eventCard(ev, base, mode) {
  const card = el('article', `ev ${SEV[ev.severity] || ''}`);
  card.dataset.id = ev.id;
  card.dataset.t0 = ev.t0;
  card.dataset.t1 = ev.t1;
  card.dataset.seek = ev.peak_t ?? ev.t0;

  const h = el('header');
  h.appendChild(el('span', `sev ${SEV[ev.severity] || 'low'}`, ev.severity || '—'));
  h.appendChild(el('span', 'pat', ev.pattern || '?'));
  h.appendChild(el('span', 'seat', `seat ${ev.sid}`));
  h.appendChild(el('span', 't', `${ts(ev.t0)} – ${ts(ev.t1)}`));
  card.appendChild(h);

  if (ev.text) card.appendChild(el('p', 't1text', ev.text));

  const c = el('div', 'conf');
  c.appendChild(el('span', null, 'tier 1'));
  const bar = el('div', 'bar');
  const fill = el('i');
  fill.style.width = pct(ev.confidence);
  bar.appendChild(fill);
  c.appendChild(bar);
  c.appendChild(el('span', null, pct(ev.confidence)));
  if (ev.co_firing && ev.co_firing.length) {
    c.appendChild(el('span', null, `· with ${ev.co_firing.length} other pattern(s)`));
  }
  card.appendChild(c);

  if (ev.crop) {
    const fig = el('figure', 'evid');
    const img = el('img');
    img.loading = 'lazy';
    img.src = base + 'crops/' + ev.crop;
    img.alt = `frames shown to the VLM for ${ev.id}`;
    fig.appendChild(img);
    fig.appendChild(el('figcaption',
      null, 'the exact frames the VLM was shown — check them against its wording below'));
    card.appendChild(fig);
  }

  const vb = vlmBlock(ev, mode);
  if (mode === 'replay' && ev.reviewed) vb.classList.add('hide');   // revealed by the playhead
  card.appendChild(vb);
  return card;
}

/* ------------------------------------------------------------------------------------ the viewer */

function renderViewer(mount, man, { base, mode }) {
  mount.textContent = '';
  const wrap = el('div', 'viewer');

  /* ---- left: player + timeline + meta ---- */
  const left = el('div');
  const pl = el('div', 'card player');
  const vid = el('video');
  vid.controls = true;
  vid.preload = 'metadata';
  vid.playsInline = true;
  if (man.poster) vid.poster = base + man.poster;
  if (man.video) {
    const src = el('source');
    src.src = base + man.video;
    src.type = 'video/mp4';
    vid.appendChild(src);
  }
  pl.appendChild(vid);
  const tl = el('div', 'timeline');
  pl.appendChild(tl);
  left.appendChild(pl);

  const meta = el('div', 'card meta');
  const dur = Number(man.duration_s) || 0;
  const covered = Number(man.covered_s) || dur;
  [['clip', man.clip], ['analysed', `${covered.toFixed(1)}s`], ['seats tracked', man.n_seats],
   ['events', man.n_events], ['VLM-answered', `${man.n_reviewed} / ${man.n_events}`],
   ['baseline warmup', `${man.warmup_s}s`], ['model', man.vlm_model],
   ['total wall clock', `${man.timings_s?.total_s ?? '—'}s`]]
    .forEach(([k, v]) => {
      if (v == null) return;
      const s = el('span');
      s.append(document.createTextNode(k + ' '));
      s.appendChild(el('b', null, String(v)));
      meta.appendChild(s);
    });
  left.appendChild(meta);
  wrap.appendChild(left);

  /* ---- right: event list ---- */
  const right = el('div', 'ecol');
  const head = el('div', 'card ehead');
  head.appendChild(el('h2', null, mode === 'replay' ? 'Verdict feed' : 'Events'));
  const sub = el('span', 'sub',
    mode === 'replay' ? 'revealing in sync with playback' : `${man.n_events} events, earliest first`);
  head.appendChild(sub);
  let revealAll = null;
  if (mode === 'replay') {
    revealAll = el('button', null, 'reveal all');
    head.appendChild(revealAll);
  }
  right.appendChild(head);

  const list = el('div', 'elist');
  const cards = new Map();
  (man.events || []).forEach(ev => {
    const c = eventCard(ev, base, mode);
    cards.set(ev.id, c);
    list.appendChild(c);
  });
  if (!(man.events || []).length) {
    list.appendChild(el('div', 'note warn', 'No events. On a short clip that means the per-student '
      + 'baseline never had enough history to compare against — not that nothing happened.'));
  }
  right.appendChild(list);
  wrap.appendChild(right);
  mount.appendChild(wrap);

  if (man.short_clip_warning) {
    const n = el('div', 'note warn');
    n.appendChild(el('b', null, 'Short clip. '));
    n.append(document.createTextNode(man.short_clip_warning));
    mount.insertBefore(n, wrap);
  }
  if (man.duration_note) {
    const n = el('div', 'note warn');
    n.appendChild(el('b', null, 'Header vs content. '));
    n.append(document.createTextNode(man.duration_note));
    mount.insertBefore(n, wrap);
  }
  // The disagreement rate, stated up front. Tier 2's job is to knock flags DOWN, so a page that
  // showed only the flags would be advertising the detector instead of reporting on it.
  const ta = man.vlm_tally;
  if (ta && man.n_reviewed) {
    const n = el('div', 'note');
    n.appendChild(el('b', null, `VLM corroborated ${ta.yes} of ${man.n_reviewed} flags `));
    n.append(document.createTextNode(
      `and did not corroborate ${ta.no}. It is a second opinion on tier 1's geometry, and it `
      + `disagrees more often than it agrees — that is the point of it. `));
    if (!ta.unclear) {
      n.append(el('b', null, 'It answered “unclear” zero times, '));
      n.append(document.createTextNode(
        'despite being asked to when a crop is unreadable — so treat its confidence as a '
        + 'self-report, not a probability, and check every claim against the crop beside it.'));
    }
    mount.insertBefore(n, wrap);
  }
  if (!man.video_info && man.video) {
    const n = el('div', 'note bad', 'The H.264 transcode failed, so the player is showing the raw '
      + 'mp4v render. Some browsers will not decode it — the event list below is unaffected.');
    mount.insertBefore(n, wrap);
  }

  /* ---- timeline marks ----
   * Laid out on the DECODED span, not the container's declared duration. These clips' headers
   * overstate their length (the hero mkv claims 88.4 s and decodes 76.6 s), and the annotated render
   * is one frame per sampled row, so its real length is the decoded span. Using the declared number
   * would slide every marker left of the frame it points at. `vid.duration`, once the player reports
   * it, is the authority. */
  let span = covered || dur;
  const marks = new Map();
  const layout = () => {
    if (!span) return;
    (man.events || []).forEach(ev => {
      const i = marks.get(ev.id);
      if (!i) return;
      const t0 = Number(ev.t0) || 0, t1 = Number(ev.t1) || t0;
      i.style.left = `${Math.min(100, (t0 / span) * 100)}%`;
      i.style.width = `${Math.max(0.35, ((t1 - t0) / span) * 100)}%`;
    });
  };
  (man.events || []).forEach(ev => {
    const i = el('i', SEV[ev.severity] || 'low');
    i.title = `${ev.id} ${ev.pattern} seat ${ev.sid} @ ${ts(ev.t0)}`;
    tl.appendChild(i);
    marks.set(ev.id, i);
  });
  layout();
  const ph = el('div', 'ph');
  ph.style.left = '0%';
  tl.appendChild(ph);

  vid.addEventListener('loadedmetadata', () => {
    if (Number.isFinite(vid.duration) && vid.duration > 1) { span = vid.duration; layout(); }
  });

  tl.addEventListener('click', e => {
    if (!span) return;
    const r = tl.getBoundingClientRect();
    vid.currentTime = Math.max(0, Math.min(span - 0.05, ((e.clientX - r.left) / r.width) * span));
  });

  /* ---- click an event, jump the video there ---- */
  list.addEventListener('click', e => {
    const card = e.target.closest('.ev');
    if (!card) return;
    const t = Number(card.dataset.seek);
    if (!Number.isNaN(t)) {
      vid.currentTime = Math.max(0, t - 1.0);          // a beat before the peak, for context
      vid.play().catch(() => {});
    }
  });

  /* ---- playhead drives highlighting, and reveals verdicts in replay mode ---- */
  let activeKey = '';
  const revealed = new Set();
  vid.addEventListener('timeupdate', () => {
    const t = vid.currentTime;
    if (span) ph.style.left = `${Math.min(100, (t / span) * 100)}%`;

    const act = [];
    cards.forEach((c, id) => {
      const on = t >= Number(c.dataset.t0) - 0.3 && t <= Number(c.dataset.t1) + 0.3;
      c.classList.toggle('act', on);
      const m = marks.get(id);
      if (m) m.classList.toggle('act', on);
      if (on) act.push(c);
      if (mode === 'replay' && t >= Number(c.dataset.t0) && !revealed.has(id)) {
        revealed.add(id);
        const vb = c.querySelector('.vlm');
        if (vb) vb.classList.remove('hide');
      }
    });
    const key = act.map(c => c.dataset.id).join(',');
    if (key && key !== activeKey) act[0].scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    activeKey = key;
  });

  if (revealAll) {
    revealAll.addEventListener('click', () => {
      list.querySelectorAll('.vlm.hide').forEach(v => v.classList.remove('hide'));
      sub.textContent = 'all verdicts shown';
      revealAll.remove();
    });
  }
  return { video: vid, scrollTo: id => cards.get(id)?.scrollIntoView({ block: 'center' }) };
}

/* --------------------------------------------------------------------------------------- routing */

const TABS = ['demo', 'test'];
function show(tab) {
  if (!TABS.includes(tab)) tab = 'demo';
  TABS.forEach(t => {
    $(`#tab-${t}`).classList.toggle('on', t === tab);
    $(`#nav-${t}`).classList.toggle('on', t === tab);
  });
  if (location.hash !== `#${tab}`) history.replaceState(null, '', `#${tab}`);
  if (tab === 'demo') loadDemo();
}
document.querySelectorAll('nav button').forEach(b =>
  b.addEventListener('click', () => show(b.dataset.tab)));
window.addEventListener('hashchange', () => show(location.hash.slice(1)));

/* ------------------------------------------------------------------------------------ demo page */

let demoLoaded = false;
async function loadDemo() {
  if (demoLoaded) return;
  demoLoaded = true;
  const mount = $('#demo-mount');
  mount.appendChild(el('div', 'note', 'loading the cached run…'));
  try {
    const r = await fetch('/api/demo');
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.error || `HTTP ${r.status}`);
    }
    renderViewer(mount, await r.json(), { base: '/media/demo/', mode: 'replay' });
  } catch (err) {
    mount.textContent = '';
    const n = el('div', 'note bad');
    n.appendChild(el('b', null, 'Demo not available. '));
    n.append(document.createTextNode(String(err.message || err)));
    mount.appendChild(n);
    demoLoaded = false;
  }
}

/* ------------------------------------------------------------------------------------ test page */

const drop = $('#drop'), fileIn = $('#file'), pickBtn = $('#pick');
const runBox = $('#run'), logBox = $('#log');
let busy = false;

function logline(txt, cls) {
  const d = el('div', cls || null, txt);
  logBox.appendChild(d);
  logBox.scrollTop = logBox.scrollHeight;
  return d;
}
function progress(phase, msg, p) {
  if (phase) $('#p-phase').textContent = phase;
  if (msg != null) $('#p-msg').textContent = msg;
  if (p != null) { $('#p-pct').textContent = `${Math.round(p)}%`; $('#p-bar').style.width = `${p}%`; }
}

pickBtn.addEventListener('click', () => fileIn.click());
fileIn.addEventListener('change', () => fileIn.files[0] && upload(fileIn.files[0]));
['dragenter', 'dragover'].forEach(e => drop.addEventListener(e, ev => {
  ev.preventDefault(); drop.classList.add('over');
}));
['dragleave', 'drop'].forEach(e => drop.addEventListener(e, ev => {
  ev.preventDefault(); drop.classList.remove('over');
}));
drop.addEventListener('drop', ev => {
  const f = ev.dataTransfer?.files?.[0];
  if (f) upload(f);
});

function upload(file) {
  if (busy) { alert('A clip is already running. One GPU, one job at a time.'); return; }
  busy = true;
  pickBtn.disabled = true;
  pickBtn.textContent = 'running…';
  runBox.classList.remove('hide');
  logBox.textContent = '';
  $('#test-mount').textContent = '';
  progress('uploading', file.name, 0);

  const fd = new FormData();
  fd.append('file', file, file.name);
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload');
  // XHR, not fetch: fetch gives no upload progress, and a 60 MB clip deserves a bar.
  xhr.upload.onprogress = e => {
    if (e.lengthComputable) progress('uploading', file.name, (e.loaded / e.total) * 100 * 0.05);
  };
  xhr.onload = () => {
    let r = {};
    try { r = JSON.parse(xhr.responseText); } catch (_) { /* fall through to the error below */ }
    if (xhr.status !== 200 || !r.job_id) {
      progress('failed', '', 0);
      logline(`upload rejected: ${r.error || `HTTP ${xhr.status}`}`, 'err');
      release();
      return;
    }
    logline(`${r.name} — ${r.mb} MB uploaded, job ${r.job_id}`);
    follow(r.job_id);
  };
  xhr.onerror = () => { logline('upload failed — is the server still running?', 'err'); release(); };
  xhr.send(fd);
}

function release() {
  busy = false;
  pickBtn.disabled = false;
  pickBtn.textContent = 'Choose a video';
}

function follow(jid) {
  const es = new EventSource(`/api/job/${jid}/stream`);
  const streamed = [];
  let viewer = null;

  es.addEventListener('phase', e => {
    const d = JSON.parse(e.data);
    progress(d.phase, d.msg, d.pct);
    logline(`[${d.phase}] ${d.msg}`);
  });
  es.addEventListener('log', e => logline(JSON.parse(e.data).msg));

  es.addEventListener('verdict', e => {
    const d = JSON.parse(e.data);
    const v = d.verdict || {};
    progress('tier 2', `verdict ${d.done}/${d.total}`, d.pct);
    const line = logline('', 'vd');
    line.append(document.createTextNode(`${v.id}  ${v.pattern} seat ${v.sid}  → `));
    const b = el('b', String(v.answer).toLowerCase() === 'yes' ? 'yes' : null, String(v.answer));
    line.appendChild(b);
    if (v.visible) line.append(document.createTextNode(`  “${v.visible}”`));
    line.title = v.question || '';
    // The claim is legible here, but the crop it came from only exists once the run finishes.
    // Clicking jumps to the paired card, which is where it can actually be checked.
    line.addEventListener('click', () => viewer && viewer.scrollTo(v.id));
    streamed.push(v.id);
  });

  es.addEventListener('done', e => {
    const d = JSON.parse(e.data);
    progress('done', `${d.manifest.n_events} events, ${d.manifest.n_reviewed} reviewed`, 100);
    logline(`finished in ${d.manifest.timings_s?.total_s}s`);
    if (streamed.length) {
      logline('↑ those lines are claims; each one is paired with its crop in the list below.');
    }
    viewer = renderViewer($('#test-mount'), d.manifest,
      { base: `/media/job/${jid}/`, mode: 'live' });
    es.close();
    release();
    refreshStatus();                       // VRAM and warm state both moved; re-read, don't guess
  });

  es.addEventListener('error', e => {
    // Two different things arrive here: our own `error` event (has data) and a transport drop (none).
    if (e.data) {
      const d = JSON.parse(e.data);
      progress('failed', d.msg, 100);
      logline(d.msg, 'err');
      if (d.trace) logline(d.trace, 'err');
      es.close();
      release();
    } else if (es.readyState === EventSource.CLOSED) {
      logline('stream closed', 'err');
      release();
    }
  });
}

/* ------------------------------------------------------------------------- status + closing the UI */

/* The header line reports what the GPU actually holds, because "warm" vs "cold" changes what the
 * next click costs by about two minutes. It used to be hardcoded text, which meant it kept claiming
 * "tier 2 ~1 s/event" on a cold server that was about to take 100 s to answer the first question. */
async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const s = await r.json();
    const g = $('#gpuline');
    g.textContent = s.line;
    g.classList.toggle('cold', !s.warm);
    return s;
  } catch (_) {
    $('#gpuline').textContent = 'server not responding';
    return null;
  }
}

function serverGone(why) {
  const o = el('div', 'gone');
  const d = el('div');
  d.appendChild(el('h2', null, why));
  d.appendChild(el('p', null, 'The GPU has been released. This page is now static — reloading will '
    + 'not work until the server is started again:'));
  d.appendChild(el('code', null, '.venv/Scripts/python.exe ui/serve.py --open'));
  o.appendChild(d);
  document.body.appendChild(o);
}

$('#quit').addEventListener('click', async () => {
  if (busy) { alert('A clip is still running. Closing now would throw away that GPU work.'); return; }
  if (!confirm('Stop the server and free the GPU? The next start pays the warm-up again.')) return;
  const b = $('#quit');
  b.disabled = true;
  b.textContent = 'closing…';
  try {
    const r = await fetch('/api/shutdown', { method: 'POST' });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      b.disabled = false;
      b.textContent = 'Close UI';
      alert(`Could not close: ${e.error || `HTTP ${r.status}`}`);
      return;
    }
    serverGone('UI closed.');
  } catch (_) {
    // The socket dying mid-reply is the expected outcome, not a failure -- we asked it to stop.
    serverGone('UI closed.');
  }
});

/* ------------------------------------------------------------------------------------------- start */

show(location.hash.slice(1) || 'demo');
refreshStatus();
