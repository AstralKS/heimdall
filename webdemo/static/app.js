/* Heimdall proctoring review — front end.
 *
 * Design constraints that shaped this file:
 *  - Videos are never preloaded. Seven clips are ~46 MB total; a phone that
 *    fetches them all on load stalls before the first tap. Each card ships a
 *    poster JPEG and only creates a <video> when tapped.
 *  - Video failure is surfaced, not swallowed. If a decode fails anyway the
 *    stage shows a message and a direct file link instead of a black rectangle,
 *    because "nothing happened" is the worst possible demo state.
 *  - No template strings are fed untrusted input; labels come from filenames on
 *    disk, so they are still escaped before hitting innerHTML.
 */
'use strict';

var M = null;
var HERO_ID = 'scored_0098';

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
    return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
  });
}
function el(id) { return document.getElementById(id); }
function mb(n) { return (n / 1048576).toFixed(n < 1048576 ? 2 : 1) + ' MB'; }
function secs(n) { return Number(n).toFixed(1) + 's'; }

/* ---------------------------------------------------------------- video ---- */
function buildStage(stage, clip, opts) {
  opts = opts || {};
  var bust = clip.rebuilt_at ? ('?v=' + encodeURIComponent(clip.rebuilt_at)) : '';
  var tag = clip.w + '×' + clip.h + ' · ' + secs(clip.dur) +
            ' · ' + mb(clip.bytes);

  stage.innerHTML =
    '<button class="poster" type="button" aria-label="Play ' + esc(clip.title) + '">' +
      (clip.poster ? '<img src="' + esc(clip.poster + bust) + '" alt="" ' +
                     (opts.eager ? '' : 'loading="lazy"') + '>' : '') +
      '<span class="play"></span>' +
    '</button>' +
    '<span class="stage-tag mono">' + esc(tag) + '</span>';

  stage.querySelector('.poster').addEventListener('click', function () {
    play(stage, clip, bust);
  });
}

function play(stage, clip, bust) {
  var v = document.createElement('video');
  v.setAttribute('playsinline', '');        // iOS: stay inline, don't go fullscreen
  v.setAttribute('webkit-playsinline', '');
  v.controls = true;
  v.preload = 'auto';
  v.autoplay = true;
  v.muted = true;                           // required for programmatic autoplay
  v.loop = true;
  if (clip.poster) v.poster = clip.poster + bust;
  v.src = clip.src + bust;

  v.addEventListener('error', function () { fail(stage, clip, bust); });
  v.addEventListener('loadeddata', function () {
    v.muted = false;                        // unmute once it is actually decoding
  });

  stage.innerHTML = '';
  stage.appendChild(v);

  var p = v.play();
  if (p && p.catch) {
    p.catch(function () {
      // Autoplay blocked: the controls are already visible, so leave it paused.
      v.muted = false;
    });
  }

  // If nothing has decoded after 9 s, assume the format is not playable here.
  setTimeout(function () {
    if (v.parentNode === stage && v.readyState === 0) fail(stage, clip, bust);
  }, 9000);
}

function fail(stage, clip, bust) {
  stage.innerHTML =
    '<div class="vfail">' +
      '<span>This browser would not decode the clip.</span>' +
      '<a href="' + esc(clip.src + bust) + '" download>Download ' +
        esc(clip.id) + '.mp4 (' + esc(mb(clip.bytes)) + ')</a>' +
    '</div>';
}

/* --------------------------------------------------------------- details ---- */
function chipsHtml(badges) {
  return (badges || []).map(function (b, i) {
    var cls = i === 0 ? 'chip hot' : 'chip';
    return '<span class="' + cls + '">' + esc(b) + '</span>';
  }).join('');
}

function statsHtml(stats) {
  if (!stats || !stats.length) return '';
  return '<div class="kv">' + stats.map(function (s) {
    return '<div class="k">' + esc(s.k) + '</div><div class="v">' + esc(s.v) + '</div>';
  }).join('') + '</div>';
}

/* The signature block: one row per student, the highest window risk the scorer
 * assigned them, straight out of the pipeline's events[]. */
function riskHtml(clip) {
  var ev = clip.events || [];
  if (!ev.length) {
    return '<p class="rnote">No scored windows in this clip. The scorer needs a ' +
      'full window before it emits anything, so a clip shorter than the window ' +
      'length reports detections and Student_IDs but no risk.</p>';
  }

  var bySid = {};
  ev.forEach(function (e) {
    var k = String(e.sid);
    if (!bySid[k] || e.fused > bySid[k].fused) bySid[k] = e;
    bySid[k].n = (bySid[k].n || 0) + 1;
  });
  var rows = Object.keys(bySid).map(function (k) { return bySid[k]; });
  rows.sort(function (a, b) { return b.fused - a.fused; });

  var cats = clip.categories || {};
  var catHtml = Object.keys(cats).map(function (c) {
    return '<span class="cat ' + esc(c) + '">' + esc(c) + ' ' + esc(cats[c]) + '</span>';
  }).join('');

  var max = Math.max.apply(null, rows.map(function (r) { return r.fused; }).concat([0.001]));

  return (catHtml ? '<div class="cats">' + catHtml + '</div>' : '') +
    '<div class="risk">' +
      '<div class="risk-head"><span>seat</span><span>peak window risk</span></div>' +
      rows.map(function (r) {
        var pct = Math.max(3, Math.round((r.fused / max) * 100));
        var hot = r.cat === 'suspicious';
        return '<div class="rrow">' +
          '<span class="rsid">ID ' + esc(r.sid) + '</span>' +
          '<span class="rbar"><i class="' + esc(r.cat) + '" style="width:' + pct + '%"></i></span>' +
          '<span class="rval' + (hot ? ' suspicious' : '') + '">' +
            esc(r.fused.toFixed(3)) + '</span>' +
        '</div>';
      }).join('') +
      '<p class="rnote">' + esc(rows.length) + ' students · ' + esc(ev.length) +
        ' scored windows · fused score, higher is more anomalous.</p>' +
    '</div>';
}

function detailsHtml(clip) {
  var inner = riskHtml(clip) + statsHtml(clip.stats) +
    (clip.note ? '<p class="note">' + esc(clip.note) + '</p>' : '') +
    '<div class="kv"><div class="k">Source render</div>' +
      '<div class="v">' + esc(clip.source_path) + '</div>' +
      '<div class="k">Re-encoded</div><div class="v">' +
        esc(mb(clip.src_bytes)) + ' → ' + esc(mb(clip.bytes)) + ' H.264</div>' +
    '</div>';
  return '<details class="disc"><summary>Readings</summary>' + inner + '</details>';
}

/* ----------------------------------------------------------------- render --- */
function renderHero(clip) {
  if (!clip) return;
  el('hero-title').textContent = clip.title;
  el('hero-sub').textContent = clip.subtitle;
  el('hero-blurb').textContent = clip.blurb;
  el('hero-chips').innerHTML = chipsHtml(clip.badges);
  buildStage(el('hero-stage'), clip, { eager: true });
  el('hero').hidden = false;
}

function cardHtml(clip) {
  return '<article class="card" data-clip="' + esc(clip.id) + '">' +
    '<div class="stage" data-stage="' + esc(clip.id) + '"></div>' +
    '<div class="card-body">' +
      '<h3 class="card-title">' + esc(clip.title) + '</h3>' +
      '<p class="card-meta">' + esc(clip.subtitle) + ' · ' +
        esc(clip.frames) + ' frames @ ' + esc(clip.fps) + ' fps</p>' +
      '<p class="card-blurb">' + esc(clip.blurb) + '</p>' +
      '<div class="chips">' + chipsHtml(clip.badges) + '</div>' +
      detailsHtml(clip) +
    '</div>' +
  '</article>';
}

function renderClips(clips) {
  var host = el('clips');
  host.innerHTML = clips.map(cardHtml).join('');
  clips.forEach(function (c) {
    var stage = host.querySelector('[data-stage="' + c.id + '"]');
    if (stage) buildStage(stage, c);
  });
  el('clips-sub').textContent = clips.length +
    ' rendered overlays, re-encoded for phone playback. Tap a frame to play.';
  el('sect-clips').hidden = false;
}

function renderGalleries(gals) {
  var host = el('galleries');
  host.innerHTML = gals.map(function (g) {
    return '<section class="gal">' +
      '<div class="gal-head">' +
        '<h3 class="gal-name">' + esc(g.title) + '</h3>' +
        '<span class="gal-count mono">' + esc(g.items.length) + '</span>' +
      '</div>' +
      '<p class="gal-sub">' + esc(g.subtitle) + '</p>' +
      '<div class="grid">' + g.items.map(function (it, i) {
        return '<button class="tile" type="button" data-full="' + esc(it.full) +
          '" data-label="' + esc(it.label) + '" data-path="' + esc(it.source_path) +
          '" aria-label="Enlarge ' + esc(it.label) + '">' +
          '<img src="' + esc(it.thumb) + '" alt="" loading="lazy" decoding="async">' +
          '<span class="tile-n">' + (i + 1) + '</span>' +
        '</button>';
      }).join('') + '</div>' +
    '</section>';
  }).join('');

  var total = gals.reduce(function (a, g) { return a + g.items.length; }, 0);
  el('gal-sub').textContent = total +
    ' annotated frames across ' + gals.length + ' stages. Tap to enlarge.';
  el('sect-gal').hidden = false;

  host.addEventListener('click', function (e) {
    var t = e.target.closest ? e.target.closest('.tile') : null;
    if (t) openLightbox(t.dataset.full, t.dataset.label, t.dataset.path);
  });
}

/* -------------------------------------------------------------- lightbox --- */
function openLightbox(src, label, path) {
  el('lb-img').src = src;
  el('lb-label').textContent = label || '';
  el('lb-path').textContent = path || '';
  el('lightbox').hidden = false;
  document.body.style.overflow = 'hidden';
}
function closeLightbox() {
  el('lightbox').hidden = true;
  el('lb-img').src = '';
  document.body.style.overflow = '';
}

/* ---------------------------------------------------------------- runner --- */
var poll = null;

function paintRun(s) {
  el('run-state').hidden = false;
  el('run-stage').textContent = s.stage || s.state;
  el('run-time').textContent = secs(s.elapsed);
  el('run-log').textContent = (s.log || []).join('\n') || '…';
  el('run-log').scrollTop = el('run-log').scrollHeight;

  var track = el('run-bar').parentNode;
  track.className = 'track';
  var pct = Math.min(95, (s.elapsed / (s.expected_s || 40)) * 100);
  if (s.state === 'done') { pct = 100; track.className = 'track done'; }
  if (s.state === 'error') { pct = 100; track.className = 'track err'; }
  el('run-bar').style.width = pct + '%';

  if (s.state === 'error') {
    el('run-stage').textContent = 'failed — ' + (s.error || 'unknown');
  }
}

function applyResult(res) {
  if (!res || !res.clip_id) return;
  var clip = null;
  for (var i = 0; i < M.clips.length; i++) {
    if (M.clips[i].id === res.clip_id) { clip = M.clips[i]; break; }
  }
  if (!clip) return;

  if (res.info) { clip.w = res.info.w; clip.h = res.info.h;
                  clip.frames = res.info.frames; clip.dur = res.info.dur;
                  clip.bytes = res.info.bytes; }
  if (res.meta) { clip.badges = res.meta.badges; clip.stats = res.meta.stats;
                  clip.categories = res.meta.categories; clip.events = res.meta.events; }
  clip.rebuilt_at = String(res.cachebust || Date.now());

  // Re-render just this card, then bring it into view so the result is obvious.
  var card = document.querySelector('.card[data-clip="' + clip.id + '"]');
  if (card) {
    card.outerHTML = cardHtml(clip);
    card = document.querySelector('.card[data-clip="' + clip.id + '"]');
    buildStage(card.querySelector('.stage'), clip);
    var d = card.querySelector('details.disc');
    if (d) d.open = true;
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
}

function tick() {
  fetch('/api/analyze', { cache: 'no-store' })
    .then(function (r) { return r.json(); })
    .then(function (s) {
      paintRun(s);
      if (s.state === 'running') return;
      clearInterval(poll); poll = null;
      el('run-btn').disabled = false;
      el('run-btn').textContent = s.state === 'done'
        ? 'Run again' : 'Retry analysis';
      if (s.state === 'done') applyResult(s.result);
    })
    .catch(function () {
      clearInterval(poll); poll = null;
      el('run-btn').disabled = false;
      el('run-stage').textContent = 'lost contact with the server';
    });
}

function startRun() {
  el('run-btn').disabled = true;
  el('run-btn').textContent = 'Analysing…';
  fetch('/api/analyze', { method: 'POST' })
    .then(function (r) { return r.json(); })
    .then(function (s) {
      paintRun(s);
      if (poll) clearInterval(poll);
      poll = setInterval(tick, 1200);
    })
    .catch(function () {
      el('run-btn').disabled = false;
      el('run-btn').textContent = 'Analyse probe clip';
      el('run-state').hidden = false;
      el('run-stage').textContent = 'could not reach the server';
    });
}

/* ------------------------------------------------------------------ boot --- */
function health() {
  fetch('/api/health', { cache: 'no-store' })
    .then(function (r) { return r.json(); })
    .then(function (h) {
      el('conn').className = 'conn ok';
      el('conn-txt').textContent = h.time;
    })
    .catch(function () {
      el('conn').className = 'conn bad';
      el('conn-txt').textContent = 'offline';
    });
}

function boot() {
  fetch('manifest.json', { cache: 'no-store' })
    .then(function (r) {
      if (!r.ok) throw new Error('manifest ' + r.status);
      return r.json();
    })
    .then(function (m) {
      M = m;
      var hero = null, rest = [];
      m.clips.forEach(function (c) {
        if (c.id === HERO_ID && !hero) hero = c; else rest.push(c);
      });
      if (!hero && m.clips.length) { hero = m.clips[0]; rest = m.clips.slice(1); }

      renderHero(hero);
      if (rest.length) renderClips(rest);
      if (m.galleries && m.galleries.length) renderGalleries(m.galleries);

      el('foot-line').textContent = 'catalog ' + m.generated + '  ·  ' +
        m.totals.clips + ' clips  ·  ' + m.totals.images + ' frames  ·  ' +
        mb(m.totals.media_bytes);
      el('sect-run').hidden = false;
      el('boot').hidden = true;

      // Reattach to a run already in flight (e.g. page reloaded mid-analysis).
      fetch('/api/analyze', { cache: 'no-store' })
        .then(function (r) { return r.json(); })
        .then(function (s) {
          if (s.state === 'running') {
            el('run-btn').disabled = true;
            el('run-btn').textContent = 'Analysing…';
            paintRun(s);
            poll = setInterval(tick, 1200);
          }
        })
        .catch(function () {});
    })
    .catch(function (e) {
      var b = el('boot');
      b.className = 'boot err';
      b.innerHTML = '<div><p>Could not load the catalog.</p>' +
        '<p class="mono">' + esc(e.message) + '</p>' +
        '<p class="mono">run: python webdemo/build_media.py</p></div>';
    });

  el('run-btn').addEventListener('click', startRun);
  el('lb-close').addEventListener('click', closeLightbox);
  el('lightbox').addEventListener('click', function (e) {
    if (e.target.id !== 'lb-img') closeLightbox();
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && !el('lightbox').hidden) closeLightbox();
  });

  health();
  setInterval(health, 15000);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
