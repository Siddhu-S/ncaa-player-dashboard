/* Game Plan page: state, storage and rendering. The model is in skills.js. */
(function () {
  'use strict';
  const S = window.GamePlanSkills;
  const OUR_TEAM = 'UC San Diego';
  const DEFAULT_OPPONENT = 'UC Irvine';
  const STORAGE_KEY = 'ucsd_game_plan_v1';
  const SLOT_LABELS = ['PG', 'SG', 'SF', 'PF', 'C'];
  const RATINGS_CSV = 'https://raw.githubusercontent.com/Siddhu-S/ncaa-player-dashboard/ratings-data/player-ratings.csv';
  const $ = (id) => document.getElementById(id);

  let model = null;
  let ratings = { status: 'loading', byKey: new Map(), byName: new Map(), through: '' };
  let state = null;

  // ── Storage ────────────────────────────────────────────────────────────
  function emptyState() {
    return { version: 1, opponent: DEFAULT_OPPONENT, ours: [], tags: {}, notes: {},
             teams: {}, lineups: [], extraPool: [] };
  }
  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) return { ...emptyState(), ...JSON.parse(raw) };
    } catch (e) { /* storage blocked or corrupt; start fresh */ }
    return emptyState();
  }
  function saveState() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (e) { /* ignore */ }
  }
  function teamPlan(team) {
    if (!state.teams[team]) state.teams[team] = { schemes: [], note: '', their: [] };
    return state.teams[team];
  }
  const tagsFor = (id) => state.tags[id] || [];

  // ── Helpers ────────────────────────────────────────────────────────────
  function esc(v) {
    return String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(toast.t);
    toast.t = setTimeout(() => el.classList.remove('show'), 2600);
  }
  const player = (id) => model.byId.get(String(id));
  const validIds = (ids) => (ids || []).map(String).filter((id) => model.byId.has(id));
  const fmt = (v, d = 1) => (Number.isFinite(v) ? (v > 0 ? '+' : '') + v.toFixed(d) : '—');

  function ourPool() {
    const roster = model.teams.get(OUR_TEAM)?.roster || [];
    const extras = validIds(state.extraPool).map(player).filter((p) => p.team !== OUR_TEAM);
    return { roster, extras };
  }
  function ourStarters() { return (model.teams.get(OUR_TEAM)?.starters || []).map((p) => p.id); }
  function theirStarters(team) { return (model.teams.get(team)?.starters || []).map((p) => p.id); }

  function currentOurs() {
    const ids = validIds(state.ours);
    return ids.length === 5 ? ids : ourStarters();
  }
  function currentTheirs() {
    const plan = teamPlan(state.opponent);
    const ids = validIds(plan.their).filter((id) => player(id).team === state.opponent);
    return ids.length === 5 ? ids : theirStarters(state.opponent);
  }

  function profileFor(ids, name) {
    const players = ids.map(player);
    const prof = S.lineupProfile(model, players, tagsFor);
    prof.name = name;
    return prof;
  }

  // ── Ratings feed ───────────────────────────────────────────────────────
  const normName = (s) => String(s || '').toLowerCase().normalize('NFD').replace(/[̀-ͯ]/g, '')
    .replace(/\b(jr|sr|ii|iii|iv)\b\.?/g, '').replace(/[^a-z]/g, '');
  const normTeam = (s) => String(s || '').toLowerCase().replace(/\bst\b\.?/g, 'state').replace(/[^a-z]/g, '');

  function parseCsv(text) {
    const rows = [];
    let row = [], field = '', quoted = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (quoted) {
        if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
        else if (c === '"') quoted = false;
        else field += c;
      } else if (c === '"') quoted = true;
      else if (c === ',') { row.push(field); field = ''; }
      else if (c === '\n' || c === '\r') {
        if (c === '\r' && text[i + 1] === '\n') i++;
        row.push(field); rows.push(row); row = []; field = '';
      } else field += c;
    }
    if (field || row.length) { row.push(field); rows.push(row); }
    return rows;
  }

  async function loadRatings() {
    const url = window.frameElement?.dataset?.ratingsCsv || RATINGS_CSV;
    try {
      const res = await fetch(url, { cache: 'no-cache' });
      if (!res.ok) throw new Error(res.status);
      const rows = parseCsv(await res.text());
      const head = rows.shift();
      const col = (n) => head.indexOf(n);
      const num = (v) => (v === '' || v == null ? null : Number(v));
      rows.forEach((r) => {
        if (r.length < head.length) return;
        const rec = { bpm: num(r[col('bpm')]), rapm: num(r[col('rapm')]), epm: num(r[col('epm')]) };
        const n = normName(r[col('player_name')]);
        ratings.byKey.set(`${n}|${normTeam(r[col('team')])}`, rec);
        if (!ratings.byName.has(n)) ratings.byName.set(n, []);
        ratings.byName.get(n).push(rec);
        ratings.through = r[col('through_date')] || ratings.through;
      });
      ratings.status = 'ready';
    } catch (e) {
      ratings.status = 'failed';
    }
    renderRatings();
    renderSaved();
  }
  function ratingFor(p) {
    const n = normName(p.name);
    const exact = ratings.byKey.get(`${n}|${normTeam(p.team)}`);
    if (exact) return exact;
    const byName = ratings.byName.get(n);
    return byName && byName.length === 1 ? byName[0] : null;
  }
  function ratingSums(ids) {
    const out = { epm: 0, bpm: 0, rapm: 0, have: { epm: 0, bpm: 0, rapm: 0 } };
    ids.map(player).forEach((p) => {
      const r = ratingFor(p);
      ['epm', 'bpm', 'rapm'].forEach((k) => {
        if (r && Number.isFinite(r[k])) { out[k] += r[k]; out.have[k]++; }
      });
    });
    return out;
  }

  // ── Rendering: opponent ────────────────────────────────────────────────
  function renderOpponentSelect() {
    const byConf = new Map();
    [...model.teams.values()].forEach((t) => {
      if (t.name === OUR_TEAM) return;
      if (!byConf.has(t.conf)) byConf.set(t.conf, []);
      byConf.get(t.conf).push(t.name);
    });
    const ourConf = model.teams.get(OUR_TEAM)?.conf;
    const confs = [...byConf.keys()].sort((a, b) => (a === ourConf ? -1 : b === ourConf ? 1 : a.localeCompare(b)));
    $('opp-select').innerHTML = confs.map((c) => `<optgroup label="${esc(c)}">${
      byConf.get(c).sort().map((t) => `<option value="${esc(t)}">${esc(t)}</option>`).join('')}</optgroup>`).join('');
    $('opp-select').value = state.opponent;
  }

  function renderOpponentCard(them) {
    const plan = teamPlan(state.opponent);
    $('scheme-chips').innerHTML = S.SCHEMES.map((s) => `
      <label class="chip"><input type="checkbox" value="${s.id}" ${plan.schemes.includes(s.id) ? 'checked' : ''}>
      <span>${esc(s.label)}</span></label>`).join('');
    $('opp-note').value = plan.note || '';
    // Identity: their three strongest and weakest skills, by their starting five.
    const keys = S.SKILL_KEYS.map((k) => ({ k, p: them.pct[k] }));
    const strong = [...keys].sort((a, b) => b.p - a.p).slice(0, 3).filter((x) => x.p >= 60);
    const weak = [...keys].sort((a, b) => a.p - b.p).slice(0, 3).filter((x) => x.p <= 40);
    const pill = (x, cls) => `<span class="pill ${cls}">${esc(S.SKILLS[x.k].label)} · ${S.rankText(x.p)}</span>`;
    $('opp-identity').innerHTML = `
      <div class="mini-label">${esc(state.opponent)} identity, from their starters</div>
      <div class="pill-row">${strong.map((x) => pill(x, 'good')).join('') || '<span class="hint">No standout strengths</span>'}</div>
      <div class="pill-row">${weak.map((x) => pill(x, 'bad')).join('') || '<span class="hint">No clear weaknesses</span>'}</div>`;
    $('saved-opp').textContent = state.opponent;
  }

  // ── Rendering: lineups ─────────────────────────────────────────────────
  function playerOption(p, selected) {
    const label = `${p.name} · ${p.role || '—'} · ${p.ht || ''} · ${p.mpg} mpg`;
    return `<option value="${esc(p.id)}" ${selected ? 'selected' : ''}>${esc(label)}</option>`;
  }
  function badgeHtml(p) {
    const skills = S.playerSkills(p, tagsFor(p.id));
    const auto = S.playerBadges(skills).map((b) => `<span class="badge ${b.warn ? 'warn' : ''}">${esc(b.label)}</span>`);
    const tagged = tagsFor(p.id).length ? [`<span class="badge tagged">${tagsFor(p.id).length} coach tag${tagsFor(p.id).length > 1 ? 's' : ''}</span>`] : [];
    return auto.concat(tagged).join('');
  }

  function renderSlots(side, ids) {
    const el = $(side === 'us' ? 'our-slots' : 'their-slots');
    let options;
    if (side === 'us') {
      const { roster, extras } = ourPool();
      options = (sel) => `<optgroup label="${esc(OUR_TEAM)}">${roster.map((p) => playerOption(p, p.id === sel)).join('')}</optgroup>`
        + (extras.length ? `<optgroup label="Added players">${extras.map((p) => playerOption(p, p.id === sel)).join('')}</optgroup>` : '');
    } else {
      const roster = model.teams.get(state.opponent)?.roster || [];
      options = (sel) => roster.map((p) => playerOption(p, p.id === sel)).join('');
    }
    el.innerHTML = ids.map((id, i) => {
      const p = player(id);
      const dup = ids.indexOf(id) !== i;
      return `<div class="slot ${dup ? 'dup' : ''}">
        <div class="slot-pos">${SLOT_LABELS[i]}</div>
        <div class="slot-main">
          <select data-side="${side}" data-slot="${i}" aria-label="${side === 'us' ? 'Our' : 'Their'} ${SLOT_LABELS[i]}">${options(id)}</select>
          <div class="slot-meta">${dup ? '<span class="badge warn">Listed twice</span>' : ''}${badgeHtml(p)}</div>
        </div>
        <button type="button" class="btn btn-quiet slot-info" data-player="${esc(id)}" aria-label="Scout ${esc(p.name)}">Scout</button>
      </div>`;
    }).join('');
  }

  function renderExtraPool() {
    const extras = ourPool().extras;
    $('extra-pool').innerHTML = extras.map((p) => `
      <span class="pill">${esc(p.name)} <span class="hint">${esc(p.team)}</span>
      <button type="button" class="x" data-remove-extra="${esc(p.id)}" aria-label="Remove ${esc(p.name)}">×</button></span>`).join('');
  }

  // ── Rendering: verdict and report ──────────────────────────────────────
  function verdictWords(score) {
    if (score >= 0.6) return ['Good matchup', 'good'];
    if (score >= 0.15) return ['Slight edge', 'good'];
    if (score > -0.15) return ['Even matchup', 'mid'];
    if (score > -0.6) return ['Slight disadvantage', 'bad'];
    return ['Tough matchup', 'bad'];
  }

  function renderVerdict(us, them, report) {
    const [word, cls] = verdictWords(report.score);
    const top = (list) => (list[0] ? esc(list[0].title) : 'nothing major');
    $('verdict').innerHTML = `
      <div class="verdict ${cls}">
        <div class="verdict-word">${word}</div>
        <div class="verdict-text">This lineup's biggest edge vs. ${esc(state.opponent)}: <strong>${top(report.edges)}</strong>.
        Biggest worry: <strong>${top(report.dangers)}</strong>.</div>
      </div>
      <div class="verdict-counts">
        <div><span class="big good-text">${report.edges.length}</span> edges</div>
        <div><span class="big bad-text">${report.dangers.length}</span> danger spots</div>
      </div>`;
  }

  function reportItem(item) {
    const why = item.why.map(([label, p]) => `<span>${esc(label)}: <strong>${S.rankText(p)}</strong></span>`).join('');
    const level = item.strength >= 0.7 ? 'Major' : item.strength >= 0.35 ? 'Clear' : 'Minor';
    return `<article class="item">
      <div class="item-head"><h3>${esc(item.title)}</h3><span class="level">${level}</span></div>
      <p>${esc(item.text)}</p>
      <div class="why">${why}</div>
    </article>`;
  }

  function renderReport(report, theirIds) {
    $('edges').innerHTML = report.edges.map(reportItem).join('')
      || '<p class="empty">No clear edges for this lineup against them. Try more shooting or a different defensive look.</p>';
    // Scouting notes on their players, from coach tendencies and notes.
    const notes = theirIds.map(player).map((p) => {
      const tendencies = tagsFor(p.id).map((id) => S.TAG_BY_ID[id]).filter((t) => t && !t.effects).map((t) => t.label);
      const note = state.notes[p.id];
      if (!tendencies.length && !note) return '';
      return `<li><strong>${esc(p.name)}</strong>${tendencies.length ? `: ${esc(tendencies.join(', '))}` : ''}${note ? `<div class="hint">${esc(note)}</div>` : ''}</li>`;
    }).join('');
    $('dangers').innerHTML = (report.dangers.map(reportItem).join('')
      || '<p class="empty">No major danger spots. This lineup holds up across the board.</p>')
      + (notes ? `<div class="scout-notes"><div class="mini-label">Your scouting notes on their lineup</div><ul>${notes}</ul></div>` : '');
  }

  // ── Rendering: profile comparison ──────────────────────────────────────
  function bar(p, cls) {
    return `<div class="bar ${cls}"><div class="bar-fill" style="width:${Math.max(2, p).toFixed(0)}%"></div><div class="bar-mid"></div></div>`;
  }
  function leaderText(prof, key) {
    const list = prof.leaders[key];
    const fmtV = (x) => (key === 'size' ? S.inches(x.value) : Math.round(x.value));
    return list.map((x) => `${esc(S.lastName(x.player))} <span class="hint">${fmtV(x)}</span>`).join(' · ');
  }
  function renderProfile(us, them) {
    const groups = [['Offense', 'off'], ['Defense and size', 'def']];
    const rows = (side) => [...S.SKILL_KEYS.filter((k) => S.SKILLS[k].side === side), ...(side === 'def' ? ['size'] : [])];
    const label = (k) => (k === 'size' ? 'Size' : S.SKILLS[k].label);
    const explain = (k) => (k === 'size' ? 'average height' : S.SKILLS[k].explain);
    $('profile').innerHTML = groups.map(([title, side]) => `
      <div class="prof-group"><div class="mini-label">${title}</div>
      ${rows(side).map((k) => `
        <details class="prof-row">
          <summary>
            <span class="prof-label">${esc(label(k))}</span>
            <span class="prof-side"><span class="prof-val ${S.tierClass(us.pct[k])}">${esc(S.describeValue(k, us))}</span>${bar(us.pct[k], 'us')}</span>
            <span class="prof-side"><span class="prof-val ${S.tierClass(them.pct[k])}">${esc(S.describeValue(k, them))}</span>${bar(them.pct[k], 'them')}</span>
          </summary>
          <div class="prof-detail">
            <p><strong>Measured by</strong> ${esc(explain(k))}. <strong>Lineup rule:</strong> ${esc(S.COMBINE_TEXT[k])}</p>
            <p><strong>Us</strong> (${S.rankText(us.pct[k])}): ${leaderText(us, k)}</p>
            <p><strong>Them</strong> (${S.rankText(them.pct[k])}): ${leaderText(them, k)}</p>
          </div>
        </details>`).join('')}
      </div>`).join('');
  }

  // ── Rendering: position grid ───────────────────────────────────────────
  function renderPositions(usIds, themIds) {
    const ours = usIds.map(player);
    const theirs = S.orderByPosition(themIds.map(player));
    const topScorer = theirs.reduce((a, b) => (b.ppg > a.ppg ? b : a), theirs[0]);
    const rows = ours.map((u, i) => {
      const t = theirs[i];
      const us = S.playerSkills(u, tagsFor(u.id));
      const ts = S.playerSkills(t, tagsFor(t.id));
      const diff = (t.htIn || 0) - (u.htIn || 0);
      const notes = [];
      if (t === topScorer) notes.push(['bad', `Their top scorer (${t.ppg} ppg)`]);
      if (diff >= 3) notes.push(['bad', `Gives up ${diff} inches`]);
      if (diff <= -3) notes.push(['good', `${-diff}-inch size edge`]);
      if (ts.shooting >= 80) notes.push([us.perimeter < 50 ? 'bad' : 'mid', 'Stay attached to a shooter']);
      if (ts.rim >= 80 && us.perimeter < 50) notes.push(['bad', 'Drive threat vs. weaker on-ball defender']);
      if (ts.creation >= 80) notes.push(['mid', 'Self-creator: best defender candidate']);
      if (us.discipline < 20 && ts.rim >= 60) notes.push(['bad', `${S.lastName(u)} foul trouble risk`]);
      if (us.rim >= 75 && ts.perimeter < 35) notes.push(['good', `${S.lastName(u)} can attack him off the dribble`]);
      const tendencies = tagsFor(t.id).map((id) => S.TAG_BY_ID[id]).filter((x) => x && !x.effects).map((x) => x.label);
      return `<tr>
        <td class="pos">${SLOT_LABELS[i]}</td>
        <td><button type="button" class="link" data-player="${esc(u.id)}">${esc(u.name)}</button><div class="hint">${esc(u.ht)} · ${esc(u.role)}</div></td>
        <td><button type="button" class="link" data-player="${esc(t.id)}">${esc(t.name)}</button><div class="hint">${esc(t.ht)} · ${esc(t.role)} · ${t.ppg} ppg</div>
          <div class="slot-meta">${badgeHtml(t)}</div></td>
        <td>${notes.map(([c, n]) => `<span class="note ${c}">${esc(n)}</span>`).join('') || '<span class="hint">Even</span>'}
          ${tendencies.length ? `<div class="hint">Scouted: ${esc(tendencies.join(', '))}</div>` : ''}</td>
      </tr>`;
    }).join('');
    $('positions').innerHTML = `<thead><tr><th></th><th>Us</th><th>Them</th><th>What to watch</th></tr></thead><tbody>${rows}</tbody>`;
  }

  // ── Rendering: ratings ─────────────────────────────────────────────────
  function renderRatings() {
    if (!model) return;
    const el = $('ratings');
    if (ratings.status === 'loading') { el.innerHTML = '<p class="hint">Loading the daily ratings…</p>'; return; }
    const usIds = currentOurs(), themIds = currentTheirs();
    if (ratings.status === 'failed') {
      const sum = (ids) => ids.map(player).reduce((s, p) => s + (p.bpm || 0), 0);
      el.innerHTML = `<p class="hint">The daily ratings feed did not load, so this shows Torvik BPM from the player snapshot.</p>
        ${ratingCell('BPM (Torvik)', sum(usIds), sum(themIds), 5, 5)}`;
      $('ratings-note').textContent = '';
      return;
    }
    const a = ratingSums(usIds), b = ratingSums(themIds);
    el.innerHTML = [['EPM', 'epm'], ['BPM', 'bpm'], ['RAPM', 'rapm']]
      .map(([label, k]) => ratingCell(label, a[k], b[k], a.have[k], b.have[k])).join('');
    $('ratings-note').textContent = ratings.through ? `Ratings through ${ratings.through}` : '';
  }
  function ratingCell(label, us, them, haveUs, haveThem) {
    const diff = us - them;
    const missing = (n) => (n < 5 ? ` <span class="hint">(${n}/5 rated)</span>` : '');
    return `<div class="rating">
      <div class="mini-label">${label}</div>
      <div class="rating-line"><span>Us</span><strong>${fmt(us)}</strong>${missing(haveUs)}</div>
      <div class="rating-line"><span>Them</span><strong>${fmt(them)}</strong>${missing(haveThem)}</div>
      <div class="rating-diff ${diff >= 0 ? 'good-text' : 'bad-text'}">${diff >= 0 ? 'Edge' : 'Gap'} ${fmt(diff)}</div>
    </div>`;
  }

  // ── Rendering: saved lineups ───────────────────────────────────────────
  function renderSaved() {
    if (!model) return;
    const them = profileFor(currentTheirs(), state.opponent);
    const schemes = new Set(teamPlan(state.opponent).schemes);
    const rows = state.lineups.map((l) => {
      const ids = validIds(l.ids);
      if (ids.length !== 5) return { l, broken: true };
      const report = S.matchupReport(profileFor(ids, OUR_TEAM), them, schemes);
      const epm = ratings.status === 'ready' ? ratingSums(ids).epm : null;
      return { l, ids, report, epm };
    }).sort((a, b) => (b.report?.score ?? -99) - (a.report?.score ?? -99));
    if (!rows.length) {
      $('saved').innerHTML = '<tbody><tr><td class="empty">No saved lineups yet. Build one above and save it to compare.</td></tr></tbody>';
      return;
    }
    $('saved').innerHTML = `<thead><tr><th>Lineup</th><th>Matchup</th><th>Top edge</th><th>Top worry</th><th>EPM</th><th></th></tr></thead><tbody>${
      rows.map((r) => {
        if (r.broken) {
          return `<tr><td>${esc(r.l.name)}</td><td colspan="4" class="hint">A player in this lineup is no longer in the data.</td>
            <td class="actions"><button type="button" class="btn btn-quiet" data-delete="${esc(r.l.id)}">Delete</button></td></tr>`;
        }
        const [word, cls] = verdictWords(r.report.score);
        return `<tr>
          <td><strong>${esc(r.l.name)}</strong><div class="hint">${r.ids.map((id) => esc(S.lastName(player(id)))).join(', ')}</div></td>
          <td><span class="pill ${cls}">${word}</span></td>
          <td>${esc(r.report.edges[0]?.title || '—')}</td>
          <td>${esc(r.report.dangers[0]?.title || '—')}</td>
          <td class="num">${r.epm == null ? '—' : fmt(r.epm)}</td>
          <td class="actions"><button type="button" class="btn" data-load="${esc(r.l.id)}">Load</button>
            <button type="button" class="btn btn-quiet" data-delete="${esc(r.l.id)}">Delete</button></td>
        </tr>`;
      }).join('')}</tbody>`;
  }

  // ── Player scouting dialog ─────────────────────────────────────────────
  function openPlayer(id) {
    const p = player(id);
    if (!p) return;
    const base = p.base;
    const tagged = S.playerSkills(p, tagsFor(id));
    const groups = ['Strengths', 'Weaknesses', 'Tendencies'];
    $('pd-body').innerHTML = `
      <div class="pd-head">
        <h2 id="pd-name">${esc(p.name)}</h2>
        <div class="hint">${esc(p.team)} · ${esc(p.role)} · ${esc(p.ht)} · ${esc(p.yr)} · #${esc(p.num)}</div>
        <div class="pd-stats">${[['GP', p.gp], ['MPG', p.mpg], ['PPG', p.ppg], ['Usage', p.usg], ['TS%', p.ts], ['3P%', (p.fg3 * 100).toFixed(1)], ['AST%', p.ast], ['TOV%', p.tov]]
          .map(([l, v]) => `<div><span class="mini-label">${l}</span><strong>${esc(v)}</strong></div>`).join('')}</div>
        ${p.gp * p.mpg < 60 ? '<p class="hint small">Small sample so far. Stats are pulled toward the D-I average until he plays more.</p>' : ''}
      </div>
      <div class="pd-grid">
        <div>
          <div class="mini-label">Skills vs. D-I rotation players</div>
          ${S.SKILL_KEYS.map((k) => `<div class="pd-skill">
            <span>${esc(S.SKILLS[k].label)}</span>
            <div class="bar ${tagged[k] !== base[k] ? 'tagged' : 'us'}"><div class="bar-fill" style="width:${Math.max(2, tagged[k]).toFixed(0)}%"></div><div class="bar-mid"></div></div>
            <span class="num">${Math.round(tagged[k])}${tagged[k] !== base[k] ? `<span class="hint"> (${Math.round(base[k])})</span>` : ''}</span>
          </div>`).join('')}
          <p class="hint small">Numbers are percentiles (50 = average rotation player). A number in brackets is the stats-only value before your tags.</p>
        </div>
        <div>
          ${groups.map((g) => `<fieldset class="tag-group"><legend>${g}${g === 'Tendencies' ? ' <span class="hint">(notes only)</span>' : ''}</legend>
            ${S.TAGS.filter((t) => t.group === g).map((t) => `<label class="tag"><input type="checkbox" data-tag="${t.id}" data-pid="${esc(id)}" ${tagsFor(id).includes(t.id) ? 'checked' : ''}> ${esc(t.label)}</label>`).join('')}
          </fieldset>`).join('')}
          <label class="mini-label" for="pd-note">Notes</label>
          <textarea id="pd-note" data-pid="${esc(id)}" rows="3" placeholder="What you've seen on film">${esc(state.notes[id] || '')}</textarea>
        </div>
      </div>`;
    const dlg = $('player-dialog');
    if (dlg.open) return;
    if (typeof dlg.showModal === 'function') dlg.showModal(); else dlg.setAttribute('open', '');
  }

  // ── Render everything that depends on the lineups ──────────────────────
  function render() {
    const usIds = currentOurs(), themIds = currentTheirs();
    const us = profileFor(usIds, OUR_TEAM);
    const them = profileFor(themIds, state.opponent);
    const report = S.matchupReport(us, them, new Set(teamPlan(state.opponent).schemes));
    renderOpponentCard(them);
    renderSlots('us', usIds);
    renderSlots('them', themIds);
    renderExtraPool();
    renderVerdict(us, them, report);
    renderReport(report, themIds);
    renderProfile(us, them);
    renderPositions(usIds, themIds);
    renderRatings();
    renderSaved();
  }

  function renderMethod() {
    $('method').innerHTML = `
      <p><strong>Player skills.</strong> Each skill is a percentile against Division I rotation players (25%+ of minutes). Early-season stats are pulled toward the D-I average until a player has a real sample.</p>
      <ul>${S.SKILL_KEYS.map((k) => `<li><strong>${esc(S.SKILLS[k].label)}:</strong> ${esc(S.SKILLS[k].explain)}.</li>`).join('')}</ul>
      <p><strong>Coach tags.</strong> Strength and weakness tags move the related skill by 10–25 points, so film can correct the numbers. Tendencies change nothing in the math and show up as scouting notes.</p>
      <p><strong>Lineups.</strong> Five players are combined skill by skill with the rules shown when you open a row in the skill profile. The result is ranked against all 365 D-I teams' five highest-minute players, which is the same scale used for the opponent.</p>
      <p><strong>Edges and danger spots.</strong> Rules compare one side's strength with the other side's matching weakness (for example, our offensive glass vs. their defensive glass). The scheme tags you tick, such as zone or press, change which rules apply and how much they matter. The matchup verdict adds up edges and subtracts danger spots.</p>
      <p><strong>Saved data.</strong> Tags, notes and lineups are saved in this browser only. Use Export plans to share them with the staff, and Import plans to load a file someone sent you.</p>
      <p class="hint">Player data: ${esc(model.meta.source)}, built ${esc(String(model.meta.generatedAt).slice(0, 10))}.</p>`;
  }

  // ── Events ─────────────────────────────────────────────────────────────
  function bindEvents() {
    $('opp-select').addEventListener('change', (e) => { state.opponent = e.target.value; saveState(); render(); });
    $('scheme-chips').addEventListener('change', (e) => {
      const plan = teamPlan(state.opponent);
      const set = new Set(plan.schemes);
      if (e.target.checked) set.add(e.target.value); else set.delete(e.target.value);
      plan.schemes = [...set];
      saveState(); render();
    });
    $('opp-note').addEventListener('input', (e) => { teamPlan(state.opponent).note = e.target.value; saveState(); });

    document.addEventListener('change', (e) => {
      const sel = e.target.closest('select[data-side]');
      if (sel) {
        const i = Number(sel.dataset.slot);
        if (sel.dataset.side === 'us') { const ids = currentOurs(); ids[i] = sel.value; state.ours = ids; }
        else { const ids = currentTheirs(); ids[i] = sel.value; teamPlan(state.opponent).their = ids; }
        saveState(); render();
        return;
      }
      const tag = e.target.closest('input[data-tag]');
      if (tag) {
        const pid = tag.dataset.pid;
        const set = new Set(tagsFor(pid));
        if (tag.checked) set.add(tag.dataset.tag); else set.delete(tag.dataset.tag);
        if (set.size) state.tags[pid] = [...set]; else delete state.tags[pid];
        saveState(); render();
        const scroll = $('player-dialog').scrollTop;
        openPlayer(pid);
        $('player-dialog').scrollTop = scroll;
        $('pd-body').querySelector(`input[data-tag="${tag.dataset.tag}"]`)?.focus();
      }
    });
    document.addEventListener('input', (e) => {
      if (e.target.id === 'pd-note') {
        const pid = e.target.dataset.pid;
        if (e.target.value.trim()) state.notes[pid] = e.target.value; else delete state.notes[pid];
        saveState();
      }
    });
    $('player-dialog').addEventListener('close', render);

    document.addEventListener('click', (e) => {
      const info = e.target.closest('[data-player]');
      if (info) { openPlayer(info.dataset.player); return; }
      const load = e.target.closest('[data-load]');
      if (load) {
        const l = state.lineups.find((x) => x.id === load.dataset.load);
        if (l) { state.ours = validIds(l.ids); saveState(); render(); toast(`Loaded ${l.name}`); window.scrollTo({ top: 0, behavior: 'smooth' }); }
        return;
      }
      const del = e.target.closest('[data-delete]');
      if (del) {
        const l = state.lineups.find((x) => x.id === del.dataset.delete);
        state.lineups = state.lineups.filter((x) => x.id !== del.dataset.delete);
        saveState(); renderSaved(); toast(`Deleted ${l ? l.name : 'lineup'}`);
        return;
      }
      const rm = e.target.closest('[data-remove-extra]');
      if (rm) {
        const id = rm.dataset.removeExtra;
        state.extraPool = state.extraPool.filter((x) => String(x) !== id);
        if (currentOurs().includes(id)) state.ours = ourStarters();
        saveState(); render();
      }
    });

    $('our-reset').addEventListener('click', () => { state.ours = ourStarters(); saveState(); render(); });
    $('their-reset').addEventListener('click', () => { teamPlan(state.opponent).their = []; saveState(); render(); });

    const addExtra = () => {
      const value = $('extra-search').value.trim();
      const match = model.players.find((p) => `${p.name} — ${p.team}` === value)
        || model.players.find((p) => p.name.toLowerCase() === value.toLowerCase());
      if (!match) { toast('Pick a player from the list'); return; }
      if (match.team === OUR_TEAM) { toast(`${match.name} is already on the roster`); return; }
      if (!state.extraPool.includes(match.id)) state.extraPool.push(match.id);
      $('extra-search').value = '';
      saveState(); render(); toast(`Added ${match.name}. Pick him in any slot.`);
    };
    $('extra-add').addEventListener('click', addExtra);
    $('extra-search').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); addExtra(); } });

    $('save-lineup').addEventListener('click', () => {
      const ids = currentOurs();
      if (new Set(ids).size !== 5) { toast('A player is listed twice. Fix the lineup before saving.'); return; }
      const name = $('save-name').value.trim() || ids.map((id) => S.lastName(player(id))).join(' / ');
      state.lineups.push({ id: `l${Date.now().toString(36)}`, name, ids });
      $('save-name').value = '';
      saveState(); renderSaved(); toast(`Saved ${name}`);
    });

    $('export-btn').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify({ ...state, exportedAt: new Date().toISOString() }, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `ucsd-game-plans-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      toast('Exported game plans');
    });
    $('import-file').addEventListener('change', async (e) => {
      const file = e.target.files[0];
      e.target.value = '';
      if (!file) return;
      try {
        const incoming = JSON.parse(await file.text());
        if (incoming.version !== 1 || typeof incoming.tags !== 'object') throw new Error('format');
        // Merge: imported tags, notes and team plans win; lineups are added if new.
        state.tags = { ...state.tags, ...incoming.tags };
        state.notes = { ...state.notes, ...(incoming.notes || {}) };
        state.teams = { ...state.teams, ...(incoming.teams || {}) };
        const known = new Set(state.lineups.map((l) => l.id));
        (incoming.lineups || []).forEach((l) => { if (!known.has(l.id)) state.lineups.push(l); });
        state.extraPool = [...new Set([...state.extraPool, ...(incoming.extraPool || [])])];
        saveState(); render();
        toast(`Imported plans from ${file.name}`);
      } catch (err) {
        toast('That file is not a Game Plan export. Use a file made with Export plans.');
      }
    });
  }

  // ── Start ──────────────────────────────────────────────────────────────
  async function start() {
    state = loadState();
    try {
      const res = await fetch('matchup_data.json');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      model = S.buildModel(data);
      model.meta = data.meta;
    } catch (e) {
      $('load-error').hidden = false;
      $('load-error').textContent = 'The player data did not load. Reload the page; if it keeps failing, the data file may be missing from this build.';
      $('data-note').textContent = '';
      return;
    }
    if (!model.teams.has(state.opponent)) state.opponent = model.teams.has(DEFAULT_OPPONENT) ? DEFAULT_OPPONENT : [...model.teams.keys()].find((t) => t !== OUR_TEAM);
    $('data-note').textContent = `${model.meta.players.toLocaleString()} players · stats as of ${String(model.meta.snapshotRetrievedAt || model.meta.generatedAt).slice(0, 10)}`;
    $('extra-list').innerHTML = model.players.filter((p) => p.team !== OUR_TEAM)
      .map((p) => `<option value="${esc(`${p.name} — ${p.team}`)}"></option>`).join('');
    renderOpponentSelect();
    renderMethod();
    bindEvents();
    $('gp-main').hidden = false;
    render();
    loadRatings();
  }
  start();
})();
