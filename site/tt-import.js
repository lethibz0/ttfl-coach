// Analyse du texte copié (ou lu par OCR) depuis l'app TrashTalk / TTFL -> liste de picks.
// Fonctions pures, testables avec Node : parsePicks(texte, joueurs, aujourdhui).
(function (root) {
  const MONTHS = {
    jan: 1, janv: 1, janvier: 1, january: 1,
    fev: 2, fevr: 2, fevrier: 2, feb: 2, february: 2,
    mar: 3, mars: 3, march: 3,
    avr: 4, avril: 4, apr: 4, april: 4,
    mai: 5, may: 5,
    juin: 6, jun: 6, june: 6,
    juil: 7, juillet: 7, jul: 7, july: 7,
    aou: 8, aout: 8, aug: 8, august: 8,
    sep: 9, sept: 9, septembre: 9, september: 9,
    oct: 10, octobre: 10, october: 10,
    nov: 11, novembre: 11, november: 11,
    dec: 12, decembre: 12, december: 12,
  };
  const NICK = {
    sga: "Shai Gilgeous-Alexander", kat: "Karl-Anthony Towns", wemby: "Victor Wembanyama",
    joker: "Nikola Jokic", lebron: "LeBron James", giannis: "Giannis Antetokounmpo",
    luka: "Luka Doncic", jjj: "Jaren Jackson Jr.", cp3: "Chris Paul", pg13: "Paul George",
  };

  const strip = s => String(s).normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
  const pad = n => String(n).padStart(2, "0");

  // Corrige les confusions OCR classiques à l'intérieur des mots (Nik0la -> nikola).
  function fixOcr(s) {
    return s.replace(/[a-z][a-z0-9]*[a-z0-9]/gi, w =>
      /[a-z]/i.test(w) && /\d/.test(w) && !/^\d+(pts?|e|er)$/i.test(w) && !/^x\d$/i.test(w)
        ? w.replace(/0/g, "o").replace(/1/g, "l").replace(/5/g, "s").replace(/8/g, "b") : w);
  }
  const norm = s => strip(s).replace(/[^a-z ]+/g, " ").replace(/\s+/g, " ").trim();

  function lev(a, b) {
    if (Math.abs(a.length - b.length) > 2) return 9;
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i]);
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++)
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    return d[a.length][b.length];
  }

  // Année d'une date sans année : la plus récente qui ne dépasse pas aujourd'hui (+2 j de marge).
  function withYear(m, d, today) {
    const t = new Date(today + "T12:00:00Z");
    for (const y of [t.getUTCFullYear(), t.getUTCFullYear() - 1]) {
      const s = `${y}-${pad(m)}-${pad(d)}`;
      if ((new Date(s + "T12:00:00Z") - t) / 864e5 <= 2) return s;
    }
    return `${t.getUTCFullYear() - 1}-${pad(m)}-${pad(d)}`;
  }
  const valid = (m, d) => m >= 1 && m <= 12 && d >= 1 && d <= 31;
  const addDays = (s, n) => new Date(new Date(s + "T12:00:00Z").getTime() + n * 864e5).toISOString().slice(0, 10);

  // Cherche une date dans une ligne ; renvoie {date, span:[début, fin]} ou null.
  function findDate(line, today) {
    const s = strip(line);
    let m;
    if ((m = s.match(/\b(20\d\d)-(\d\d)-(\d\d)\b/))) return { date: `${m[1]}-${m[2]}-${m[3]}`, span: [m.index, m.index + m[0].length] };
    if ((m = s.match(/\b(\d{1,2})[\/.\-](\d{1,2})(?:[\/.\-](\d{2,4}))?\b/)) && valid(+m[2], +m[1])) {
      const y = m[3] ? (m[3].length === 2 ? "20" + m[3] : m[3]) : null;
      return { date: y ? `${y}-${pad(m[2])}-${pad(m[1])}` : withYear(+m[2], +m[1], today), span: [m.index, m.index + m[0].length] };
    }
    const mon = "(janv(?:ier)?|jan(?:uary)?|fevr?(?:ier)?|feb(?:ruary)?|mars?|march|avr(?:il)?|apr(?:il)?|mai|may|juin|june?|juil(?:let)?|july?|aout|aou|aug(?:ust)?|sept?(?:embre|ember)?|oct(?:obre|ober)?|nov(?:embre|ember)?|dec(?:embre|ember)?)\\.?";
    if ((m = s.match(new RegExp("\\b(\\d{1,2})(?:er)?\\s+" + mon + "(?:\\s+(20\\d\\d))?", "i")))) {
      const mo = MONTHS[m[2].replace(".", "")];
      if (mo && valid(mo, +m[1])) return { date: m[3] ? `${m[3]}-${pad(mo)}-${pad(m[1])}` : withYear(mo, +m[1], today), span: [m.index, m.index + m[0].length] };
    }
    if ((m = s.match(new RegExp("\\b" + mon + "\\s+(\\d{1,2})(?:st|nd|rd|th)?\\b(?:,?\\s+(20\\d\\d))?", "i")))) {
      const mo = MONTHS[m[1].replace(".", "")];
      if (mo && valid(mo, +m[2])) return { date: m[3] ? `${m[3]}-${pad(mo)}-${pad(m[2])}` : withYear(mo, +m[2], today), span: [m.index, m.index + m[0].length] };
    }
    if ((m = s.match(/\b(aujourd'?hui|ce soir|today|tonight)\b/))) return { date: today, span: [m.index, m.index + m[0].length] };
    if ((m = s.match(/\b(hier|yesterday)\b/))) return { date: addDays(today, -1), span: [m.index, m.index + m[0].length] };
    return null;
  }

  function buildIndex(players) {
    const seen = new Set(), list = [];
    for (const p of players) {
      if (!p || !p.name || seen.has(p.id)) continue;
      seen.add(p.id);
      const toks = norm(p.name).split(" ").filter(t => !/^(jr|sr|ii|iii|iv)$/.test(t));
      const last = toks.slice(1).join(" ") || toks[0];
      list.push({ p, full: toks.join(" "), first: toks[0], last, lastKey: toks[toks.length - 1] });
    }
    const lastCount = {};
    for (const x of list) lastCount[x.last] = (lastCount[x.last] || 0) + 1;
    return { list, lastCount, byName: Object.fromEntries(list.map(x => [x.full, x])) };
  }

  // Trouve le joueur mentionné dans une ligne. Renvoie {p, sure} ou null.
  function findPlayer(line, idx) {
    const s = " " + norm(fixOcr(line)) + " ";
    for (const [k, name] of Object.entries(NICK)) if (s.includes(" " + k + " ")) {
      const x = idx.byName[norm(name)]; if (x) return { p: x.p, sure: true };
    }
    let best = null;
    for (const x of idx.list) {
      if (s.includes(" " + x.full + " ")) { if (!best || best.score < 3 || x.full.length > best.len) best = { x, score: 3, len: x.full.length }; continue; }
      if (best && best.score === 3) continue;
      if (s.includes(" " + x.last + " ") && x.last.length >= 3) {
        const init = new RegExp(" " + x.first[0] + " ").test(s);
        const firstOk = s.includes(" " + x.first + " ") || init;
        const prev = s.slice(0, s.indexOf(" " + x.last + " ")).trim().split(" ").pop() || "";
        const otherFirst = !firstOk && prev.length >= 3 && lev(prev, x.first) > 1; // « Anthony Edwards » ≠ Justin Edwards
        const sc = firstOk ? 2.5 : otherFirst ? 0.5 : idx.lastCount[x.last] === 1 ? 2 : 1;
        if (!best || sc > best.score) best = { x, score: sc, len: x.full.length };
        continue;
      }
      // tolérance aux fautes (OCR) sur le nom complet ou le nom de famille
      if (x.lastKey.length >= 5) {
        const words = s.trim().split(" ");
        for (let i = 0; i < words.length; i++) {
          const w = words[i];
          const tol = x.lastKey.length >= 8 ? 2 : 1;
          if (w.length >= 4 && lev(w, x.lastKey) <= tol) {
            const firstNear = i > 0 && (lev(words[i - 1], x.first) <= 1 || words[i - 1] === x.first[0]);
            const otherFirst = !firstNear && i > 0 && words[i - 1].length >= 3 && lev(words[i - 1], x.first) > 2;
            const sc = firstNear ? 2.2 : otherFirst ? 0.5 : idx.lastCount[x.last] === 1 ? 1.5 : 0.8;
            if (!best || sc > best.score) best = { x, score: sc, len: x.full.length };
          }
        }
      }
    }
    if (!best || best.score < 1.5) return null;
    return { p: best.x.p, sure: best.score >= 2 };
  }

  // Score TTFL : un nombre de la ligne hors date, de préférence suivi de « pts » / « TTFL ».
  function findScore(line, dateSpan) {
    let s = strip(line);
    if (dateSpan) s = s.slice(0, dateSpan[0]) + " ".repeat(dateSpan[1] - dateSpan[0]) + s.slice(dateSpan[1]);
    s = s.replace(/x\s?2|×\s?2/g, "   ").replace(/\b\d{1,2}[h:]\d\d\b/g, " ");
    let m = s.match(/(-?\d{1,3})(?:[.,]\d)?\s*(?:pts?|points?|ttfl)\b/);
    if (m) return +m[1];
    const nums = [...s.matchAll(/(?:^|[^\w.,])(-?\d{1,3})(?![\w.,]?\d)/g)].map(x => +x[1]).filter(n => n >= -20 && n <= 150);
    return nums.length ? nums[nums.length - 1] : null;
  }

  function parsePicks(text, players, today) {
    const idx = buildIndex(players);
    const lines = String(text || "").split(/\r?\n/).map(l => l.trim()).filter(Boolean);
    const items = lines.map((l, i) => {
      const d = findDate(l, today);
      const pl = findPlayer(d ? l.slice(0, d.span[0]) + " " + l.slice(d.span[1]) : l, idx);
      return { i, line: l, date: d && d.date, dspan: d && d.span, pl, x2: /(^|[^a-z])(x\s?2|×\s?2|double)([^a-z0-9]|$)/i.test(l) };
    });
    const out = [];
    for (const it of items.filter(x => x.pl)) {
      // date : même ligne, sinon la plus proche au-dessus, sinon juste en dessous
      let date = it.date, from = it;
      for (let k = it.i - 1; !date && k >= 0 && it.i - k <= 4; k--) {
        if (items[k].pl && items[k].pl.p.id !== it.pl.p.id && !items[k].date) break;
        if (items[k].date) { date = items[k].date; from = items[k]; }
      }
      for (let k = it.i + 1; !date && k < items.length && k - it.i <= 2; k++) {
        if (items[k].pl) break;
        if (items[k].date) { date = items[k].date; from = items[k]; }
      }
      // score : même ligne, sinon les lignes suivantes sans joueur ni date
      let score = findScore(it.line.replace(/[A-Za-zÀ-ÿ'’.-]*[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'’.-]*/g, w => /^(pts?|points?|ttfl)$/i.test(w) ? w : " ".repeat(w.length)), it.dspan);
      let x2 = it.x2;
      for (let k = it.i + 1; k < items.length && k - it.i <= 3; k++) {
        if (items[k].pl || (items[k].date && items[k] !== from)) break;
        if (score == null) score = findScore(items[k].line, items[k].dspan);
        x2 = x2 || items[k].x2;
      }
      if (from !== it && from.i < it.i) x2 = x2 || from.x2 && !items.slice(from.i + 1, it.i).some(x => x.pl);
      out.push({ date: date || null, id: it.pl.p.id, name: it.pl.p.name, team: it.pl.p.team || "", score, x2, sure: it.pl.sure && !!date, line: it.line });
    }
    // une seule ligne par date (on garde la plus sûre / la première)
    const byDate = new Map(), res = [];
    for (const r of out) {
      if (!r.date) { res.push(r); continue; }
      const prev = byDate.get(r.date);
      if (!prev) { byDate.set(r.date, r); res.push(r); }
      else if (prev.id === r.id) { if (prev.score == null) prev.score = r.score; prev.x2 = prev.x2 || r.x2; }
      else { r.sure = false; prev.sure = false; res.push(r); }
    }
    return res.sort((a, b) => String(b.date).localeCompare(String(a.date)));
  }

  const api = { parsePicks, findDate, findPlayer, findScore, buildIndex, norm, fixOcr };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.TTImport = api;
})(this);
