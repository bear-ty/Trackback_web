const $ = id => document.getElementById(id);
const artwork = [
  ['Input Video', 'input', 'input'],
  ['Reference Overlay', 'ref_overlay', 'ref'],
  ['Raw Execution', 'raw_exec', 'raw'],
  ['TrackBack Execution', 'trackback_exec', 'full']
];
const palettes = new Map([
  ['EMDB', 'EMDB'],
  ['MotionPRO', 'MotionPRO & RICH'],
  ['RICH', 'MotionPRO & RICH']
]);

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}

function ready(video, signal) {
  if (video.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const finish = fn => {
      video.removeEventListener('canplay', success);
      video.removeEventListener('error', failure);
      signal.removeEventListener('abort', cancelled);
      fn();
    };
    const success = () => finish(resolve);
    const failure = () => finish(() => reject(new Error('Media could not be decoded')));
    const cancelled = () => finish(() => reject(new DOMException('Cancelled', 'AbortError')));
    if (signal.aborted) return cancelled();
    video.addEventListener('canplay', success);
    video.addEventListener('error', failure);
    signal.addEventListener('abort', cancelled);
  });
}

class Quartet {
  constructor() {
    this.videos = [];
    this.rate = 1;
    this.loop = true;
    this.duration = 1;
    this.frame = 0;
    this.playing = false;
    this.position = 0;
    this.ticket = 0;
    $('play-btn').onclick = () => this.playing ? this.pause() : this.play();
    $('reset').onclick = () => { this.pause(); this.seek(0); this.play(); };
    $('seek').oninput = e => this.seek(Number(e.target.value));
    $('rate').onchange = e => {
      this.rate = Number(e.target.value);
      this.videos.forEach(v => { v.playbackRate = this.rate; });
    };
    $('loop').onclick = () => {
      this.loop = !this.loop;
      $('loop').setAttribute('aria-pressed', this.loop);
    };
    new IntersectionObserver(([entry]) => { if (!entry.isIntersecting) this.pause(); })
      .observe($('tiles'));
    document.addEventListener('visibilitychange', () => { if (document.hidden) this.pause(); });
  }

  bind(c) {
    this.pause();
    this.life?.abort();
    this.life = new AbortController();
    for (const old of this.videos) {
      old.removeAttribute('src');
      old.load();
    }
    this.videos = [];
    this.position = 0;
    this.duration = c.steps / c.fps;
    this.activeMedia = false;
    $('media-status').textContent = '';
    $('tiles').replaceChildren();
    for (const [label, file, role] of artwork) {
      const tile = element('div', 'tile ' + role);
      const header = element('header');
      header.append(element('i'), document.createTextNode(label));
      const v = document.createElement('video');
      v.muted = true;
      v.playsInline = true;
      v.preload = 'none';
      v.setAttribute('aria-label', label + ' — ' + c.name);
      const path = 'assets/cases/' + c.slug + '/' + file;
      const version = '?clip=' + encodeURIComponent(c.id) + '&steps=' + c.steps;
      v.poster = path + '.jpg' + version;
      v.dataset.file = path + '.mp4' + version;
      v.addEventListener('error', () => {
        this.pause();
        $('media-status').textContent = 'Video unavailable. Reload the page to retry.';
      }, {signal: this.life.signal});
      tile.append(header, v);
      $('tiles').append(tile);
      this.videos.push(v);
    }
    this.videos[0].addEventListener('ended', () => {
      if (!this.playing) return;
      if (this.loop) { this.pause(); this.seek(0); this.play(); }
      else { this.pause(); this.seek(this.duration); }
    }, {signal: this.life.signal});
    $('seek').max = this.duration;
    this.update(0);
  }

  attach() {
    if (this.activeMedia) return;
    this.activeMedia = true;
    for (const v of this.videos) {
      v.preload = 'auto';
      v.src = v.dataset.file;
      v.load();
    }
  }

  update(time) {
    $('seek').value = time;
    $('clock').value = time.toFixed(2) + ' / ' + this.duration.toFixed(2) + ' s';
  }

  button(playing) {
    $('play-btn').setAttribute('aria-label', (playing ? 'Pause' : 'Play') + ' all four videos');
    $('play-btn').querySelector('use').setAttribute('href', playing ? '#pause' : '#play');
    $('play-btn').querySelector('span').textContent = playing ? 'Pause' : 'Play';
  }

  pause() {
    ++this.ticket;
    this.playing = false;
    cancelAnimationFrame(this.frame);
    if (this.activeMedia && this.videos[0]?.readyState >= 2) {
      this.position = this.videos[0].currentTime;
      this.update(this.position);
    }
    for (const v of this.videos) v.pause();
    this.button(false);
  }

  seek(time) {
    this.attach();
    const wasPlaying = this.playing;
    this.pause();
    this.position = Math.max(0, Math.min(time, this.duration));
    for (const v of this.videos) v.currentTime = this.position;
    this.update(this.position);
    if (wasPlaying) this.play();
  }

  async play() {
    const ticket = ++this.ticket;
    this.attach();
    this.playing = true;
    this.button(true);
    try {
      const videos = this.videos;
      if (this.position >= this.duration - .008) this.position = 0;
      // Start all four media elements within the user gesture (also works on iOS).
      for (const v of videos) {
        v.playbackRate = this.rate;
        v.currentTime = this.position;
      }
      await Promise.all(videos.flatMap(v => [v.play(), ready(v, this.life.signal)]));
      if (ticket !== this.ticket) return;
      $('media-status').textContent = '';
      const tick = () => {
        if (ticket !== this.ticket || !this.playing) return;
        const clock = videos[0].currentTime;
        this.position = clock;
        this.update(clock);
        for (const v of videos.slice(1)) {
          const drift = clock - v.currentTime;
          if (v.seeking || v.ended) continue;
          if (Math.abs(drift) > .045) v.currentTime = clock;
          else v.playbackRate = Math.abs(drift) > .012 ? this.rate * (1 + 1.8 * drift) : this.rate;
        }
        this.frame = requestAnimationFrame(tick);
      };
      tick();
    } catch (err) {
      if (ticket !== this.ticket || err.name === 'AbortError') return;
      this.pause();
      $('media-status').textContent = 'Playback could not start. Press Play to retry.';
    }
  }
}

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('Missing ' + url);
  return response.json();
}

async function gallery() {
  const specs = await json('scripts/cases.json');
  const cases = await Promise.all(specs.map(async spec => ({
    ...spec, ...await json('assets/cases/' + spec.slug + '/source.json?clip=' + encodeURIComponent(spec.id) + '&steps=' + spec.steps)
  })));
  const player = new Quartet();
  function buttons(parent, labels, active, action) {
    parent.replaceChildren(...labels.map(label => {
      const b = element('button', '', label);
      b.type = 'button';
      b.setAttribute('aria-pressed', label === active);
      b.onclick = () => action(label);
      return b;
    }));
  }
  function show(c, focus) {
    const group = palettes.get(c.dataset);
    const groups = [...new Set(cases.map(x => palettes.get(x.dataset)))];
    buttons($('groups'), groups, group, g => show(cases.find(x => palettes.get(x.dataset) === g), 'groups'));
    const rows = cases.filter(x => palettes.get(x.dataset) === group);
    buttons($('cases'), rows.map(x => x.short), c.short, name => show(rows.find(x => x.short === name), 'cases'));
    if (focus) {
      $(focus).querySelector('[aria-pressed=true]').focus({preventScroll: true});
      const url = new URL(location.href);
      url.searchParams.set('case', c.slug);
      url.hash = 'gallery';
      history.replaceState(null, '', url);
    }
    const excerpt = c.steps < c.archive.full.steps;
    $('recording').textContent = c.dataset + ' · ' + (c.steps / c.fps).toFixed(2) +
      (excerpt ? '\u00a0s excerpt' : '\u00a0s');
    $('recording').title = c.id;
    $('case-title').textContent = c.name;
    $('interpretation').textContent = c.description;
    const metrics = $('case-metrics');
    metrics.replaceChildren(element('span', 'metric-key', 'Hum-XY · Raw → TrackBack'));
    const values = c.window_mean_hum_xy_mm ? [
      ['Clip average', c.window_mean_hum_xy_mm],
      ['Final second', c.last_second_mean_hum_xy_mm]
    ] : [['At ' + (c.matched_step / c.fps).toFixed(2) + ' s', c.hum_xy_mm]];
    for (const [label, mm] of values) {
      if (!mm) continue;
      const line = element('div', 'metric-line');
      line.append(element('span', '', label),
        element('strong', '', Math.round(mm.raw) + ' → ' + Math.round(mm.full) + ' mm'));
      metrics.append(line);
    }
    if (c.archive.raw.steps < c.steps)
      metrics.append(element('span', 'outcome', 'Raw ended early · TrackBack completed'));
    player.bind(c);
  }
  const requested = new URLSearchParams(location.search).get('case');
  show(cases.find(c => c.slug === requested) || cases[0]);
}

gallery().catch(() => { $('media-status').textContent = 'The gallery could not load. Reload the page to retry.'; });

let copyTimer;
$('copy').onclick = async () => {
  const bib = $('bib').textContent;
  const span = $('copy').querySelector('span');
  try {
    if (!navigator.clipboard) throw new Error('Clipboard unavailable');
    await navigator.clipboard.writeText(bib);
    span.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents($('bib'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    span.textContent = document.execCommand('copy') ? 'Copied' : 'Text selected';
  }
  $('copy-feedback').textContent = span.textContent;
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { span.textContent = 'Copy'; $('copy-feedback').textContent = ''; }, 1700);
};
