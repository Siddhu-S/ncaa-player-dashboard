/* Game Plan skill model.
 *
 * Every player, every UCSD lineup and every opponent lineup is described with
 * the same skills, so the two sides can be compared directly.
 *
 *   1. Player skills: each stat is turned into a percentile against Division I
 *      rotation players (0 = lowest, 100 = highest, already flipped so higher
 *      is always better). Coach tags then nudge those percentiles.
 *   2. Lineup skills: five players are combined with a rule that fits how each
 *      skill works on the floor (spacing counts shooters, rim protection leans
 *      on the best shot-blocker, ball security follows who has the ball).
 *   3. Lineup percentiles: a lineup is ranked against every Division I team's
 *      five highest-minute players, so "80" means "better than 80% of starting
 *      fives".
 *   4. Matchup rules compare our lineup percentiles with theirs and turn the
 *      big gaps into plain-language edges and danger spots.
 *
 * Pure functions only: no DOM. Loaded by the page and by the Node tests.
 */
(function (root) {
  'use strict';

  // ── Player skills ──────────────────────────────────────────────────────
  // parts: [stat, weight]; a negative weight means lower is better.
  const SKILLS = {
    shooting:   { label: 'Shooting',            side: 'off', parts: [['fg3a40', 0.5], ['fg3', 0.5]],
                  explain: '3-point volume and 3P%' },
    rim:        { label: 'Rim pressure',        side: 'off', parts: [['rim40', 0.6], ['fta40', 0.4]],
                  explain: 'shots at the rim and free throws drawn' },
    creation:   { label: 'Shot creation',       side: 'off', parts: [['usg', 0.5], ['unast', 0.5]],
                  explain: 'usage and share of made shots that were unassisted' },
    playmaking: { label: 'Playmaking',          side: 'off', parts: [['ast', 1]],
                  explain: 'assist rate' },
    security:   { label: 'Ball security',       side: 'off', parts: [['tov', -1]],
                  explain: 'turnover rate' },
    efficiency: { label: 'Scoring efficiency',  side: 'off', parts: [['ts', 1]],
                  explain: 'true shooting %' },
    oreb:       { label: 'Offensive glass',     side: 'off', parts: [['orb', 1]],
                  explain: 'offensive rebound rate' },
    rimprot:    { label: 'Rim protection',      side: 'def', parts: [['blk', 0.8], ['htIn', 0.2]],
                  explain: 'block rate and height' },
    perimeter:  { label: 'Perimeter defense',   side: 'def', parts: [['stl', 0.5], ['dbpm', 0.5]],
                  explain: 'steal rate and defensive BPM; a rough estimate, so coach tags matter most here' },
    disruption: { label: 'Forcing turnovers',   side: 'def', parts: [['stl', 1]],
                  explain: 'steal rate' },
    dreb:       { label: 'Defensive glass',     side: 'def', parts: [['drb', 1]],
                  explain: 'defensive rebound rate' },
    discipline: { label: 'Foul discipline',     side: 'def', parts: [['pf40', -1]],
                  explain: 'fouls per 40 minutes' },
  };
  const SKILL_KEYS = Object.keys(SKILLS);

  // How each skill combines across five players. Values are player percentiles.
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  const max = (xs) => Math.max(...xs);
  const topTwoMean = (xs) => mean([...xs].sort((a, b) => b - a).slice(0, 2));
  const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

  // A player counts as a full shooter from the 80th percentile, not at all below 40th.
  function shooterShare(pct) { return clamp((pct - 40) / 40, 0, 1); }

  const COMBINE = {
    shooting:   (s) => s.reduce((n, x) => n + shooterShare(x), 0),
    rim:        mean,
    creation:   topTwoMean,
    playmaking: (s) => 0.6 * max(s) + 0.4 * mean(s),
    security:   null,  // usage-weighted, handled below
    efficiency: null,  // usage-weighted
    oreb:       mean,
    rimprot:    (s) => 0.6 * max(s) + 0.4 * mean(s),
    perimeter:  mean,
    disruption: mean,
    dreb:       mean,
    discipline: mean,
  };
  const COMBINE_TEXT = {
    shooting:   'Counts real shooters: a player is a full shooter at the 80th percentile and does not count below the 40th.',
    rim:        'Average of the five players.',
    creation:   'Average of the two best creators, since a lineup needs one or two.',
    playmaking: 'Mostly the best passer (60%), plus the lineup average.',
    security:   'Weighted by usage, so the players who handle the ball most count most.',
    efficiency: 'Weighted by usage, so the players who shoot most count most.',
    oreb:       'Average of the five players.',
    rimprot:    'Mostly the best shot-blocker (60%), plus the lineup average.',
    perimeter:  'Average of the five players.',
    disruption: 'Average of the five players.',
    dreb:       'Average of the five players.',
    discipline: 'Average of the five players.',
    size:       'Average height in inches.',
  };

  // ── Coach tags ─────────────────────────────────────────────────────────
  // effects nudge player percentiles; tendencies carry no effect and show up
  // as scouting notes in the matchup report.
  const TAGS = [
    { id: 'shooter',      group: 'Strengths',  label: 'Knockdown shooter',         effects: { shooting: 20 } },
    { id: 'rim-attacker', group: 'Strengths',  label: 'Attacks the rim',           effects: { rim: 20 } },
    { id: 'creator',      group: 'Strengths',  label: 'Creates own shot',          effects: { creation: 20 } },
    { id: 'playmaker',    group: 'Strengths',  label: 'Primary playmaker',         effects: { playmaking: 20 } },
    { id: 'secure',       group: 'Strengths',  label: 'Takes care of the ball',    effects: { security: 20 } },
    { id: 'on-ball',      group: 'Strengths',  label: 'Elite on-ball defender',    effects: { perimeter: 25 } },
    { id: 'switchable',   group: 'Strengths',  label: 'Switchable 1–4',            effects: { perimeter: 10 } },
    { id: 'rim-protector',group: 'Strengths',  label: 'Rim protector',             effects: { rimprot: 20 } },
    { id: 'rebounder',    group: 'Strengths',  label: 'Relentless rebounder',      effects: { oreb: 10, dreb: 15 } },
    { id: 'non-shooter',  group: 'Weaknesses', label: 'Non-shooter (gets sagged off)', effects: { shooting: -25 } },
    { id: 'turnovers',    group: 'Weaknesses', label: 'Turnover-prone',            effects: { security: -20 } },
    { id: 'foul-prone',   group: 'Weaknesses', label: 'Foul-prone',                effects: { discipline: -25 } },
    { id: 'targeted',     group: 'Weaknesses', label: 'Gets targeted on switches', effects: { perimeter: -25 } },
    { id: 'vs-length',    group: 'Weaknesses', label: 'Struggles vs. length',      effects: { rim: -15, efficiency: -10 } },
    { id: 'poor-reb',     group: 'Weaknesses', label: 'Poor rebounder',            effects: { oreb: -10, dreb: -15 } },
    { id: 'effort-d',     group: 'Weaknesses', label: 'Inconsistent defensive effort', effects: { perimeter: -10, disruption: -10 } },
    { id: 'drives-left',  group: 'Tendencies', label: 'Drives left' },
    { id: 'drives-right', group: 'Tendencies', label: 'Drives right' },
    { id: 'pull-up',      group: 'Tendencies', label: 'Pull-up shooter' },
    { id: 'catch-shoot',  group: 'Tendencies', label: 'Catch-and-shoot only' },
    { id: 'post-up',      group: 'Tendencies', label: 'Post-up threat' },
    { id: 'pnr-handler',  group: 'Tendencies', label: 'Pick-and-roll ball handler' },
    { id: 'roller',       group: 'Tendencies', label: 'Rolls hard to the rim' },
    { id: 'popper',       group: 'Tendencies', label: 'Pops for threes' },
    { id: 'cutter',       group: 'Tendencies', label: 'Active cutter' },
    { id: 'leaks-out',    group: 'Tendencies', label: 'Leaks out in transition' },
    { id: 'gambles',      group: 'Tendencies', label: 'Gambles for steals' },
    { id: 'hunts-fouls',  group: 'Tendencies', label: 'Hunts fouls' },
  ];
  const TAG_BY_ID = Object.fromEntries(TAGS.map((t) => [t.id, t]));

  // Team-level schemes the box score cannot show. Used by the matchup rules.
  const SCHEMES = [
    { id: 'zone',     label: 'Plays zone' },
    { id: 'press',    label: 'Full-court press' },
    { id: 'switch',   label: 'Switches everything' },
    { id: 'drop',     label: 'Drop coverage on ball screens' },
    { id: 'packline', label: 'Pack-line / packs the paint' },
    { id: 'fast',     label: 'Plays fast' },
    { id: 'slow',     label: 'Slows it down' },
  ];

  // ── Percentile helpers ─────────────────────────────────────────────────
  function sortedNumbers(values) {
    return values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  }

  // Share of the reference strictly below x, plus half of the ties, as 0–100.
  function percentileOf(sorted, x) {
    if (!sorted.length || !Number.isFinite(x)) return 50;
    let lo = 0, hi = sorted.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] < x) lo = mid + 1; else hi = mid; }
    let tieEnd = lo;
    while (tieEnd < sorted.length && sorted[tieEnd] === x) tieEnd++;
    return 100 * (lo + (tieEnd - lo) / 2) / sorted.length;
  }

  // ── Model ──────────────────────────────────────────────────────────────
  function rowsToPlayers(data) {
    const cols = data.columns;
    return data.rows.map((row) => {
      const p = {};
      cols.forEach((c, i) => { p[c] = row[i]; });
      p.id = String(p.id);
      return p;
    });
  }

  const POSITION_ORDER = { 'Pure PG': 1, 'Scoring PG': 1.4, 'Combo G': 2, 'Wing G': 2.6,
                           'Wing F': 3.4, 'Stretch 4': 4, 'PF/C': 4.5, 'C': 5 };
  function positionValue(p) {
    const base = POSITION_ORDER[p.role] ?? 3;
    return base + ((p.htIn || 78) - 78) * 0.05;
  }
  function orderByPosition(players) {
    return [...players].sort((a, b) => positionValue(a) - positionValue(b));
  }

  function buildModel(data) {
    const players = rowsToPlayers(data);
    const byId = new Map(players.map((p) => [p.id, p]));
    const pool = players.filter((p) => p.inPool);

    // Mean and spread of every stat a skill uses, from rotation players.
    const stats = new Set();
    SKILL_KEYS.forEach((k) => SKILLS[k].parts.forEach(([s]) => stats.add(s)));
    const norm = {};
    stats.forEach((s) => {
      const xs = pool.map((p) => p[s]).filter(Number.isFinite);
      const m = mean(xs);
      const sd = Math.sqrt(mean(xs.map((x) => (x - m) ** 2))) || 1;
      norm[s] = { m, sd };
    });
    const rawSkill = (p, k) => SKILLS[k].parts.reduce((sum, [s, w]) => {
      const v = Number.isFinite(p[s]) ? p[s] : norm[s].m;
      return sum + w * (v - norm[s].m) / norm[s].sd;
    }, 0);

    const skillRef = {};
    SKILL_KEYS.forEach((k) => { skillRef[k] = sortedNumbers(pool.map((p) => rawSkill(p, k))); });
    players.forEach((p) => {
      p.base = {};
      SKILL_KEYS.forEach((k) => { p.base[k] = percentileOf(skillRef[k], rawSkill(p, k)); });
    });

    // Teams, rosters and every team's five highest-minute players.
    const teams = new Map();
    players.forEach((p) => {
      if (!teams.has(p.team)) teams.set(p.team, { name: p.team, conf: p.conf, roster: [] });
      teams.get(p.team).roster.push(p);
    });
    teams.forEach((t) => {
      t.roster.sort((a, b) => b.mpg - a.mpg);
      t.starters = orderByPosition(t.roster.slice(0, 5));
    });

    const model = { players, byId, teams, norm, lineupRef: null };
    // Reference lineups use stats only, so coach tags never shift the scale.
    const refLineups = [...teams.values()].filter((t) => t.starters.length === 5)
      .map((t) => lineupRaw(t.starters.map((p) => p.base), t.starters));
    model.lineupRef = {};
    [...SKILL_KEYS, 'size'].forEach((k) => {
      model.lineupRef[k] = sortedNumbers(refLineups.map((l) => l[k]));
    });
    return model;
  }

  // Player percentiles after coach tags.
  function playerSkills(player, tagIds) {
    const s = { ...player.base };
    (tagIds || []).forEach((id) => {
      const tag = TAG_BY_ID[id];
      if (!tag || !tag.effects) return;
      Object.entries(tag.effects).forEach(([k, d]) => { s[k] = clamp(s[k] + d, 0, 100); });
    });
    return s;
  }

  // Raw lineup values: player percentiles combined per skill, plus height.
  function lineupRaw(skillSets, players) {
    const out = {};
    const usage = players.map((p) => (Number.isFinite(p.usg) ? p.usg : 18));
    const usageTotal = usage.reduce((a, b) => a + b, 0);
    SKILL_KEYS.forEach((k) => {
      const values = skillSets.map((s) => s[k]);
      out[k] = COMBINE[k]
        ? COMBINE[k](values)
        : values.reduce((sum, v, i) => sum + v * usage[i], 0) / usageTotal;
    });
    out.size = mean(players.map((p) => p.htIn || 78));
    return out;
  }

  // Full lineup profile: raw values, percentiles vs D-I starting fives, and
  // which players drive each skill.
  function lineupProfile(model, players, tagsFor) {
    const skillSets = players.map((p) => playerSkills(p, tagsFor ? tagsFor(p.id) : []));
    const raw = lineupRaw(skillSets, players);
    const pct = {};
    Object.keys(raw).forEach((k) => { pct[k] = percentileOf(model.lineupRef[k], raw[k]); });
    const leaders = {};
    SKILL_KEYS.forEach((k) => {
      leaders[k] = players.map((p, i) => ({ player: p, value: skillSets[i][k] }))
        .sort((a, b) => b.value - a.value);
    });
    leaders.size = players.map((p) => ({ player: p, value: p.htIn || 0 }))
      .sort((a, b) => b.value - a.value);
    return { players, skillSets, raw, pct, leaders };
  }

  // ── Plain-language helpers ─────────────────────────────────────────────
  function tierLabel(pct) {
    if (pct >= 85) return 'Elite';
    if (pct >= 67) return 'Strong';
    if (pct >= 34) return 'Average';
    if (pct >= 16) return 'Weak';
    return 'Major weakness';
  }
  function tierClass(pct) {
    if (pct >= 67) return 'good';
    if (pct >= 34) return 'mid';
    return 'bad';
  }
  function rankText(pct) {
    return pct >= 50 ? `top ${Math.max(1, Math.round(100 - pct))}%` : `bottom ${Math.max(1, Math.round(pct))}%`;
  }
  function inches(h) {
    if (!Number.isFinite(h)) return '—';
    const ft = Math.floor(h / 12);
    return `${ft}-${(h - ft * 12).toFixed(1).replace(/\.0$/, '')}`;
  }
  function lastName(p) {
    const parts = String(p.name).split(' ');
    return parts.length > 1 ? parts.slice(1).join(' ') : p.name;
  }
  function namesText(list) {
    const names = list.map(lastName);
    if (names.length <= 1) return names.join('');
    return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
  }
  // The players who carry a skill (or hold it back, when weak).
  function drivers(profile, key, { strong = true, count = 2 } = {}) {
    const list = profile.leaders[key];
    const picked = strong ? list.slice(0, count) : list.slice(-count).reverse();
    return picked.map((x) => x.player);
  }
  function describeValue(key, profile) {
    if (key === 'shooting') return `${profile.raw.shooting.toFixed(1)} shooters`;
    if (key === 'size') return `${inches(profile.raw.size)} avg`;
    return tierLabel(profile.pct[key]);
  }

  // ── Matchup rules ──────────────────────────────────────────────────────
  // hi/lo turn a percentile into 0–1 strength beyond a cutoff.
  const hi = (p, cut = 60) => Math.max(0, (p - cut) / (100 - cut));
  const lo = (p, cut = 40) => Math.max(0, (cut - p) / cut);
  const both = (a, b) => (a > 0 && b > 0 ? Math.sqrt(a * b) : 0);

  // Each rule returns a strength (0 = does not apply). Text is built only when it applies.
  const RULES = [
    {
      kind: 'edge', id: 'crash',
      test: (u, t) => both(hi(u.pct.oreb), lo(t.pct.dreb)),
      title: 'Crash the offensive glass',
      text: (u, t) => `${namesText(drivers(u, 'oreb'))} give this lineup a strong offensive glass, and ${t.name} defends the boards poorly.`,
      why: (u, t) => [['Our offensive glass', u.pct.oreb], ['Their defensive glass', t.pct.dreb]],
    },
    {
      kind: 'danger', id: 'their-glass',
      test: (u, t) => both(hi(t.pct.oreb), lo(u.pct.dreb)),
      title: 'Second chances for them',
      text: (u, t) => `${t.name} chases offensive rebounds (${namesText(drivers(t, 'oreb'))}) and this lineup is weak on the defensive glass. Everyone has to block out.`,
      why: (u, t) => [['Their offensive glass', t.pct.oreb], ['Our defensive glass', u.pct.dreb]],
    },
    {
      kind: 'danger', id: 'turnovers',
      test: (u, t) => both(hi(t.pct.disruption, 55), lo(u.pct.security, 50)) * (t.schemes.has('press') ? 1.4 : 1),
      title: 'Turnover risk',
      text: (u, t) => `${t.name} forces turnovers${t.schemes.has('press') ? ' and presses full court' : ''}, and ${namesText(drivers(u, 'security', { strong: false }))} are the most turnover-prone ball handlers here. Keep the ball in the best decision-makers' hands.`,
      why: (u, t) => [['Their steals', t.pct.disruption], ['Our ball security', u.pct.security]],
    },
    {
      kind: 'edge', id: 'press-break',
      test: (u, t) => (t.schemes.has('press') ? both(hi(u.pct.security, 55), hi(u.pct.playmaking, 55)) + 0.15 : 0),
      title: 'Built to beat the press',
      text: (u) => `This lineup protects the ball and has a real passer in ${namesText(drivers(u, 'playmaking', { count: 1 }))}. Breaking pressure can lead to numbers going the other way.`,
      why: (u) => [['Our ball security', u.pct.security], ['Our playmaking', u.pct.playmaking]],
    },
    {
      kind: 'edge', id: 'attack-rim',
      test: (u, t) => both(hi(u.pct.rim), lo(t.pct.rimprot, 45)),
      title: 'Attack the rim',
      text: (u, t) => `${t.name} has little rim protection, and ${namesText(drivers(u, 'rim'))} live at the basket.`,
      why: (u, t) => [['Our rim pressure', u.pct.rim], ['Their rim protection', t.pct.rimprot]],
    },
    {
      kind: 'danger', id: 'walled-off',
      test: (u, t) => both(hi(t.pct.rimprot), Math.max(lo(u.pct.shooting, 45), hi(u.pct.rim, 55) * 0.6)),
      title: 'Their shot-blocking walls off the paint',
      text: (u, t) => `${namesText(drivers(t, 'rimprot', { count: 1 }))} protects the rim for ${t.name}. ${u.raw.shooting < 2.5 ? `With only ${u.raw.shooting.toFixed(1)} shooters, the lane will be crowded.` : 'Drives need to end in kick-outs, not contested layups.'}`,
      why: (u, t) => [['Their rim protection', t.pct.rimprot], ['Our shooting', u.pct.shooting]],
    },
    {
      kind: 'danger', id: 'cramped',
      test: (u, t) => {
        const packs = t.schemes.has('zone') || t.schemes.has('packline');
        return lo(u.pct.shooting, packs ? 50 : 30) * (packs ? 1.3 : 0.8);
      },
      title: 'Spacing problem',
      text: (u, t) => `This lineup has ${u.raw.shooting.toFixed(1)} real shooters${t.schemes.has('zone') ? ` against a ${t.name} zone` : t.schemes.has('packline') ? ` and ${t.name} packs the paint` : ''}. Defenders can sag off ${namesText(drivers(u, 'shooting', { strong: false }))}.`,
      why: (u) => [['Our shooting', u.pct.shooting]],
    },
    {
      kind: 'edge', id: 'zone-buster',
      test: (u, t) => ((t.schemes.has('zone') || t.schemes.has('packline')) ? hi(u.pct.shooting, 55) + 0.1 : 0),
      title: 'Shooting to beat a packed defense',
      text: (u, t) => `${u.raw.shooting.toFixed(1)} real shooters, led by ${namesText(drivers(u, 'shooting'))}, make ${t.name}'s ${t.schemes.has('zone') ? 'zone' : 'pack-line'} pay for sagging.`,
      why: (u) => [['Our shooting', u.pct.shooting]],
    },
    {
      kind: 'danger', id: 'their-drives',
      test: (u, t) => both(hi(t.pct.rim), lo(u.pct.rimprot, 45)),
      title: 'They will get to the rim',
      text: (u, t) => `${namesText(drivers(t, 'rim'))} attack the basket and this lineup has little help at the rim. Build a wall early and load to the ball.`,
      why: (u, t) => [['Their rim pressure', t.pct.rim], ['Our rim protection', u.pct.rimprot]],
    },
    {
      kind: 'danger', id: 'foul-trouble',
      test: (u, t) => both(hi(t.pct.rim, 55), lo(u.pct.discipline, 45)),
      title: 'Foul trouble',
      text: (u, t) => `${t.name} draws fouls going to the rim, and ${namesText(drivers(u, 'discipline', { strong: false }))} foul often. Have a plan for early whistles.`,
      why: (u, t) => [['Their rim pressure', t.pct.rim], ['Our foul discipline', u.pct.discipline]],
    },
    {
      kind: 'edge', id: 'free-throws',
      test: (u, t) => both(hi(u.pct.rim, 55), lo(t.pct.discipline, 40)),
      title: 'Get to the free-throw line',
      text: (u, t) => `${t.name} fouls a lot (${namesText(drivers(t, 'discipline', { strong: false }))}). Drives from ${namesText(drivers(u, 'rim'))} can put them in foul trouble.`,
      why: (u, t) => [['Our rim pressure', u.pct.rim], ['Their foul discipline', t.pct.discipline]],
    },
    {
      kind: 'danger', id: 'their-shooting',
      test: (u, t) => both(hi(t.pct.shooting), Math.max(lo(u.pct.perimeter, 45), hi(u.pct.size, 70) * 0.7)),
      title: 'Their shooters can hurt this lineup',
      text: (u, t) => `${t.name} has ${t.raw.shooting.toFixed(1)} real shooters (${namesText(drivers(t, 'shooting'))}). ${u.pct.size >= 70 ? 'This is a big lineup, so closeouts will be long.' : 'This lineup is not strong on the perimeter.'} Stay attached and limit help off shooters.`,
      why: (u, t) => [['Their shooting', t.pct.shooting], ['Our perimeter defense', u.pct.perimeter]],
    },
    {
      kind: 'edge', id: 'sag-off',
      test: (u, t) => lo(t.pct.shooting, 30) * (u.pct.rimprot >= 50 ? 1.1 : 0.9),
      title: 'Sag off and protect the paint',
      text: (u, t) => `${t.name} has only ${t.raw.shooting.toFixed(1)} real shooters. Help off ${namesText(drivers(t, 'shooting', { strong: false }))} and make them beat you from outside.`,
      why: (u, t) => [['Their shooting', t.pct.shooting]],
    },
    {
      kind: 'danger', id: 'creators',
      test: (u, t) => both(hi(t.pct.creation, 65), lo(u.pct.perimeter, 50)) * (t.schemes.has('switch') ? 0.8 : 1),
      title: 'Their creators vs. our on-ball defense',
      text: (u, t) => `${namesText(drivers(t, 'creation'))} create their own shots, and this lineup lacks a stopper. Consider your best on-ball defender on ${namesText(drivers(t, 'creation', { count: 1 }))}.`,
      why: (u, t) => [['Their shot creation', t.pct.creation], ['Our perimeter defense', u.pct.perimeter]],
    },
    {
      kind: 'edge', id: 'pressure',
      test: (u, t) => both(hi(u.pct.disruption, 55), Math.max(lo(t.pct.security, 45), lo(t.pct.playmaking, 40))),
      title: 'Pressure their ball handlers',
      text: (u, t) => `${t.name} is loose with the ball (${namesText(drivers(t, 'security', { strong: false }))}), and ${namesText(drivers(u, 'disruption'))} jump passing lanes.`,
      why: (u, t) => [['Our steals', u.pct.disruption], ['Their ball security', t.pct.security]],
    },
    {
      kind: 'edge', id: 'switch-hunt',
      test: (u, t) => (t.schemes.has('switch') ? hi(u.pct.creation, 50) + 0.1 : 0),
      title: 'Hunt mismatches against the switch',
      text: (u, t) => `${t.name} switches everything. Screen to get ${namesText(drivers(u, 'creation', { count: 1 }))} isolated on a slower or smaller defender.`,
      why: (u) => [['Our shot creation', u.pct.creation]],
    },
    {
      kind: 'edge', id: 'vs-drop',
      test: (u, t) => (t.schemes.has('drop') ? Math.max(hi(u.pct.shooting, 50), hi(u.pct.creation, 55)) + 0.1 : 0),
      title: 'Punish the drop coverage',
      text: (u, t) => `${t.name} drops its big on ball screens. Pull-up jumpers from ${namesText(drivers(u, 'creation', { count: 1 }))} and pops from shooters are open.`,
      why: (u) => [['Our shooting', u.pct.shooting], ['Our shot creation', u.pct.creation]],
    },
    {
      kind: 'edge', id: 'size-edge',
      test: (u, t) => Math.max(0, (u.raw.size - t.raw.size - 1) / 2),
      title: 'Size advantage',
      text: (u, t) => `This lineup is ${(u.raw.size - t.raw.size).toFixed(1)} inches taller per player than ${t.name}'s. Post up and attack the glass.`,
      why: (u, t) => [['Our average height', u.pct.size], ['Their average height', t.pct.size]],
    },
    {
      kind: 'danger', id: 'size-gap',
      test: (u, t) => Math.max(0, (t.raw.size - u.raw.size - 1) / 2),
      title: 'Giving up size',
      text: (u, t) => `${t.name} is ${(t.raw.size - u.raw.size).toFixed(1)} inches taller per player. Expect them to post and crash. Front the post and gang-rebound.`,
      why: (u, t) => [['Our average height', u.pct.size], ['Their average height', t.pct.size]],
    },
    {
      kind: 'danger', id: 'tempo',
      test: (u, t) => (t.schemes.has('fast') ? lo(u.pct.security, 50) * 0.8 + lo(u.pct.discipline, 50) * 0.4 : 0),
      title: 'Transition defense',
      text: (u, t) => `${t.name} plays fast. Live-ball turnovers turn into layups, so sprint back and match up early.`,
      why: (u) => [['Our ball security', u.pct.security]],
    },
  ];

  function matchupReport(us, them, schemes) {
    const t = { ...them, schemes: schemes || new Set() };
    const items = [];
    RULES.forEach((rule) => {
      const strength = rule.test(us, t);
      if (!(strength > 0.05)) return;
      items.push({
        id: rule.id, kind: rule.kind, strength: Math.min(1.5, strength),
        title: rule.title, text: rule.text(us, t), why: rule.why(us, t),
      });
    });
    items.sort((a, b) => b.strength - a.strength);
    const edges = items.filter((i) => i.kind === 'edge');
    const dangers = items.filter((i) => i.kind === 'danger');
    const score = edges.reduce((s, i) => s + i.strength, 0) - dangers.reduce((s, i) => s + i.strength, 0);
    return { edges, dangers, score };
  }

  // Player badges from stats alone (shown on cards and in the matchup grid).
  const BADGES = [
    { skill: 'shooting',   min: 80, label: 'Shooter',        side: 'off' },
    { skill: 'rim',        min: 80, label: 'Rim attacker',   side: 'off' },
    { skill: 'creation',   min: 80, label: 'Self-creator',   side: 'off' },
    { skill: 'playmaking', min: 80, label: 'Playmaker',      side: 'off' },
    { skill: 'oreb',       min: 85, label: 'Crashes glass',  side: 'off' },
    { skill: 'security',   max: 15, label: 'Turnover-prone', side: 'off', warn: true },
    { skill: 'rimprot',    min: 85, label: 'Shot blocker',   side: 'def' },
    { skill: 'disruption', min: 85, label: 'Ball hawk',      side: 'def' },
    { skill: 'dreb',       min: 85, label: 'Rebounder',      side: 'def' },
    { skill: 'discipline', max: 15, label: 'Foul-prone',     side: 'def', warn: true },
  ];
  function playerBadges(skills) {
    return BADGES.filter((b) => (b.min != null ? skills[b.skill] >= b.min : skills[b.skill] <= b.max));
  }

  const api = {
    SKILLS, SKILL_KEYS, COMBINE_TEXT, TAGS, TAG_BY_ID, SCHEMES, RULES,
    percentileOf, buildModel, playerSkills, lineupProfile, matchupReport, playerBadges,
    orderByPosition, tierLabel, tierClass, rankText, inches, lastName, namesText, drivers, describeValue,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.GamePlanSkills = api;
})(typeof window !== 'undefined' ? window : globalThis);
