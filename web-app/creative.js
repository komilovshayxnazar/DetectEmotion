// Creative layer on top of the classifier (no extra model needed; everything is derived from the 7 probabilities):
//  - describe(): honest labels — "not sure" when the model is unsure, intensity ("slightly"/"very"),
//    and compound expressions when two emotions are strong at once (names after Du, Tao & Martinez, PNAS 2014).
//  - mood map: the probabilities placed on Russell's valence/arousal circumplex, drawn as a moving dot.
//  - timeline: the last 30 s of live probabilities as a stacked area chart, and a session summary.
//  - game: "Mimic the emotion" — hold the asked expression to score points.

const Creative = (() => {
  const COLORS = {
    angry: "#dc2626", disgust: "#65a30d", fear: "#7c3aed", happy: "#f59e0b",
    neutral: "#64748b", sad: "#2563eb", surprise: "#db2777",
  };
  const EMOJI = { angry: "😠", disgust: "🤢", fear: "😨", happy: "😄", neutral: "😐", sad: "😢", surprise: "😮" };
  const ADJ = { angry: "angry", disgust: "disgusted", fear: "fearful", happy: "happy", neutral: "neutral", sad: "sad", surprise: "surprised" };

  // Approximate positions on Russell's circumplex (valence = unpleasant..pleasant, arousal = calm..excited).
  const VA = {
    angry: [-0.7, 0.65], disgust: [-0.75, 0.3], fear: [-0.6, 0.8], happy: [0.8, 0.45],
    neutral: [0, 0], sad: [-0.7, -0.5], surprise: [0.35, 0.9],
  };

  // Compound expressions (Du et al. 2014 names). Key = the two classes in alphabetical order.
  const COMPOUND = {
    "happy+surprise": "happily surprised", "disgust+happy": "happily disgusted",
    "fear+sad": "sadly fearful", "angry+sad": "sadly angry", "sad+surprise": "sadly surprised",
    "disgust+sad": "sadly disgusted", "angry+fear": "fearfully angry", "fear+surprise": "fearfully surprised",
    "disgust+fear": "fearfully disgusted", "angry+surprise": "angrily surprised",
    "angry+disgust": "angrily disgusted", "disgust+surprise": "disgustedly surprised",
    "happy+sad": "bittersweet",
  };

  const UNSURE_BELOW = 0.4;     // top probability under this: the model says it is not sure
  const MIX_SECOND = 0.25;      // second emotion at least this strong ...
  const MIX_GAP = 0.25;         // ... and this close to the first: a compound expression

  let classes = [];

  // Text for the heading: { text, emoji, kind: "unsure" | "mixed" | "single" }
  function describe(probs, top = null) {
    const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]);
    const t = top ?? order[0];
    const s = order[0] === t ? order[1] : order[0];
    const ct = classes[t], cs = classes[s], pt = probs[t], ps = probs[s];
    const pct = (p) => `${Math.round(p * 100)}%`;
    if (pt < UNSURE_BELOW) {
      return { kind: "unsure", emoji: "🤔", text: `Not sure — maybe ${ct} (${pct(pt)}) or ${cs} (${pct(ps)})` };
    }
    const key = [ct, cs].sort().join("+");
    if (ct !== "neutral" && cs !== "neutral" && ps >= MIX_SECOND && pt - ps < MIX_GAP) {
      const name = COMPOUND[key] ?? `${ADJ[ct]} and ${ADJ[cs]}`;
      return { kind: "mixed", emoji: EMOJI[ct] + EMOJI[cs], text: `${name} (${ct} ${pct(pt)} + ${cs} ${pct(ps)})` };
    }
    if (ct === "neutral") return { kind: "single", emoji: EMOJI[ct], text: `neutral (${pct(pt)})` };
    const level = pt >= 0.75 ? "very " : pt < 0.55 ? "slightly " : "";
    return { kind: "single", emoji: EMOJI[ct], text: `${level}${ADJ[ct]} (${pct(pt)})` };
  }

  // ---------------- Mood map (valence / arousal) ----------------

  const trail = [];   // recent dot positions, for a short fading tail
  function moodPoint(probs) {
    let v = 0, a = 0;
    probs.forEach((p, i) => { v += p * VA[classes[i]][0]; a += p * VA[classes[i]][1]; });
    return [v, a];
  }

  function drawMood(canvas, probs, keepTrail) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, R = Math.min(W, H) / 2 - 18, cx = W / 2, cy = H / 2;
    const xy = ([v, a]) => [cx + v * R, cy - a * R];
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = "#e1e4ea";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
    ctx.fillStyle = "#8a90a0";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("excited", cx, cy - R - 5);
    ctx.fillText("calm", cx, cy + R + 13);
    ctx.textAlign = "left"; ctx.fillText("pleasant", cx + R - 44, cy - 5);
    ctx.textAlign = "right"; ctx.fillText("unpleasant", cx - R + 58, cy - 5);
    ctx.textAlign = "center";
    ctx.font = "16px system-ui, sans-serif";
    for (const c of classes) {
      const [x, y] = xy(VA[c]);
      ctx.globalAlpha = c === "neutral" ? 0.5 : 0.85;
      ctx.fillText(EMOJI[c], x, y + 6);
    }
    ctx.globalAlpha = 1;
    if (!probs) return;
    const p = moodPoint(probs);
    if (keepTrail) {
      trail.push(p);
      if (trail.length > 25) trail.shift();
    } else trail.length = 0;
    trail.forEach((q, k) => {
      const [x, y] = xy(q);
      ctx.fillStyle = `rgba(47,111,237,${(0.4 * (k + 1)) / trail.length})`;
      ctx.beginPath(); ctx.arc(x, y, 3, 0, 2 * Math.PI); ctx.fill();
    });
    const [x, y] = xy(p);
    ctx.fillStyle = "#2f6fed";
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 7, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  }

  // ---------------- Timeline and session summary ----------------

  const WINDOW_MS = 30000;
  let history = [];           // {t, probs, shown}
  let session = null;         // totals for the summary

  function resetSession() {
    history = [];
    trail.length = 0;
    session = { start: performance.now(), faceMs: 0, byClass: {}, changes: 0, last: null, lastT: null,
      streakCls: null, streakStart: 0, longest: {} };
  }

  function record(now, probs, shown) {
    history.push({ t: now, probs: probs.slice(), shown });
    while (history.length && now - history[0].t > WINDOW_MS) history.shift();
    if (!session) resetSession();
    const c = classes[shown];
    if (session.lastT !== null) {
      const dt = Math.min(now - session.lastT, 1000);   // gaps (no face) are not counted as time
      session.faceMs += dt;
      session.byClass[session.last] = (session.byClass[session.last] ?? 0) + dt;
    }
    if (session.last !== c) {
      if (session.last !== null) session.changes++;
      session.streakCls = c;
      session.streakStart = now;
    }
    session.longest[c] = Math.max(session.longest[c] ?? 0, now - session.streakStart);
    session.last = c;
    session.lastT = now;
  }

  function faceLost() { if (session) session.lastT = null; }

  function drawTimeline(canvas) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height, now = performance.now();
    ctx.clearRect(0, 0, W, H);
    const x = (t) => W - ((now - t) / WINDOW_MS) * W;
    // stacked areas, bottom to top in class order
    for (let k = classes.length - 1; k >= 0; k--) {
      ctx.fillStyle = COLORS[classes[k]];
      ctx.beginPath();
      let started = false;
      for (const h of history) {
        const top = h.probs.slice(0, k + 1).reduce((s, v) => s + v, 0);
        const px = x(h.t), py = H - top * H;
        if (!started) { ctx.moveTo(px, H); started = true; }
        ctx.lineTo(px, py);
      }
      if (!started) continue;
      ctx.lineTo(x(history[history.length - 1].t), H);
      ctx.closePath();
      ctx.fill();
    }
    ctx.fillStyle = "#8a90a0";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("−30 s", 4, 12);
    ctx.textAlign = "right";
    ctx.fillText("now", W - 4, 12);
  }

  function summary() {
    if (!session || session.faceMs < 2000) return null;
    const total = session.faceMs;
    const share = Object.entries(session.byClass).sort((a, b) => b[1] - a[1])
      .map(([c, ms]) => ({ c, pct: (100 * ms) / total }));
    const nonNeutral = share.filter((s) => s.c !== "neutral");
    return {
      seconds: Math.round(total / 1000),
      share,
      dominant: share[0]?.c,
      mostExpressed: nonNeutral[0]?.c ?? null,
      longestSmile: Math.round((session.longest.happy ?? 0) / 100) / 10,
      changes: session.changes,
    };
  }

  function renderSummary(el) {
    const s = summary();
    if (!s) { el.hidden = true; return; }
    const rows = s.share.map((r) => `
      <div class="sum-row"><span>${EMOJI[r.c]} ${r.c}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${r.pct.toFixed(1)}%;background:${COLORS[r.c]}"></div></div>
        <span class="bar-value">${r.pct.toFixed(0)}%</span></div>`).join("");
    el.innerHTML = `
      <h2>Session summary</h2>
      <p class="sum-facts">
        <b>${s.seconds} s</b> with a face in view ·
        mostly <b>${ADJ[s.dominant]}</b>${s.mostExpressed && s.mostExpressed !== s.dominant ? ` · most frequent expression: <b>${s.mostExpressed}</b>` : ""} ·
        longest smile <b>${s.longestSmile} s</b> · <b>${s.changes}</b> emotion change${s.changes === 1 ? "" : "s"}
      </p>
      ${rows}`;
    el.hidden = false;
  }

  // ---------------- Game: mimic the emotion ----------------

  // A round is won when the asked emotion is the model's top emotion (at least HIT_PROB) for HOLD_MS in total.
  // "Top emotion" rather than a fixed high probability keeps fear and disgust (the model's weakest classes) playable.
  const ROUNDS = 5, ROUND_MS = 6000, HOLD_MS = 700, HIT_PROB = 0.35;
  let game = null;

  function startGame(els) {
    const pool = classes.filter((c) => c !== "neutral");
    const targets = [];
    while (targets.length < ROUNDS) {
      const c = pool[Math.floor(Math.random() * pool.length)];
      if (c !== targets[targets.length - 1]) targets.push(c);
    }
    game = { els, targets, round: 0, score: 0, results: [], roundStart: performance.now(), held: 0, lastT: null, done: false };
    els.panel.hidden = false;
    showRound();
  }

  function stopGame() {
    if (game) game.els.panel.hidden = true;
    game = null;
  }

  function showRound() {
    const c = game.targets[game.round];
    game.els.target.textContent = `${EMOJI[c]} Look ${ADJ[c]}!`;
    game.els.info.textContent = `Round ${game.round + 1} of ${ROUNDS} · score ${game.score}`;
  }

  function endRound(hit) {
    const c = game.targets[game.round];
    const elapsed = performance.now() - game.roundStart;
    const pts = hit ? 50 + Math.round(50 * Math.max(0, 1 - elapsed / ROUND_MS)) : 0;
    game.score += pts;
    game.results.push({ c, hit, pts });
    game.round++;
    if (game.round >= ROUNDS) {
      const hits = game.results.filter((r) => r.hit).map((r) => EMOJI[r.c]).join(" ") || "none";
      game.els.target.textContent = `🏁 ${game.score} / ${ROUNDS * 100} points`;
      game.els.info.textContent = `Hit: ${hits}. Press "Play" to try again.`;
      game.els.bar.style.width = "0%";
      game.done = true;
      return;
    }
    game.els.flash.textContent = hit ? `+${pts}` : "missed";
    game.els.flash.className = `game-flash ${hit ? "hit" : "miss"}`;
    setTimeout(() => { if (game) game.els.flash.className = "game-flash"; }, 700);
    game.roundStart = performance.now();
    game.held = 0;
    game.lastT = null;
    showRound();
  }

  // Called every live frame with the smoothed probabilities (null when no face is visible).
  function gameFrame(now, probs) {
    if (!game || game.done) return;
    const c = game.targets[game.round];
    const i = classes.indexOf(c);
    const ok = !!probs && probs[i] >= HIT_PROB && probs[i] === Math.max(...probs);
    if (game.lastT !== null) game.held = ok ? game.held + (now - game.lastT) : Math.max(0, game.held - (now - game.lastT));
    game.lastT = now;
    const left = Math.max(0, 1 - (now - game.roundStart) / ROUND_MS);
    game.els.bar.style.width = `${(left * 100).toFixed(1)}%`;
    game.els.hold.style.width = `${Math.min(100, (game.held / HOLD_MS) * 100).toFixed(0)}%`;
    if (game.held >= HOLD_MS) endRound(true);
    else if (left <= 0) endRound(false);
  }

  return {
    COLORS, EMOJI,
    setClasses: (c) => { classes = c; },
    describe, drawMood, record, faceLost, drawTimeline, resetSession, renderSummary,
    startGame, stopGame, gameFrame,
    get gameOn() { return !!game && !game.done; },
  };
})();
