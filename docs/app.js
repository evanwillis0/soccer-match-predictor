// All predictions are precomputed in Python (src/models/export_site.py).
// This file only looks them up and draws them.
const $ = (id) => document.getElementById(id);
const OUTCOMES = ["H", "D", "A"];
const PAGE = 10;
const FULL_NAMES = {
  "Man City": "Manchester City",
  "Man United": "Manchester United",
  "Nott'm Forest": "Nottingham Forest",
};
const fullName = (team) => FULL_NAMES[team] ?? team;

let data;
let shown = PAGE;
let season; // the season being replayed: { summary, replay, trained_through }

// Whole-number percentages that always add up to 100.
function percents(probs) {
  const out = probs.map((p) => Math.floor(p * 100));
  const byRemainder = [0, 1, 2].sort((a, b) => (probs[b] * 100) % 1 - (probs[a] * 100) % 1);
  for (let i = 0; out[0] + out[1] + out[2] < 100; i++) out[byRemainder[i]]++;
  return out;
}
const topIndex = (probs) => probs.indexOf(Math.max(...probs));

const longDate = (iso) =>
  new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// Keep season names like 2025-26 on one line.
const withSeasons = (text) => text.split(/(\d{4}-\d{2})/).map((part, i) =>
  i % 2 ? el("span", { className: "season-name", textContent: part }) : part);

function fillTeams(select, teams) {
  select.append(...teams.map((t) => el("option", { value: t, textContent: fullName(t) })));
  select.disabled = false;
}

/* ---- Matchup ---- */

function favoriteNote(probs) {
  const top = Math.max(...probs);
  if (top < 0.7) return "";
  const [said, happened] = top < 0.8 ? [75, 69] : [84, 77];
  return ` The model tends to be too sure of big favorites: in past seasons, outcomes it put at about ${said}% happened ${happened}% of the time.`;
}

function ratingNote(home, away) {
  const gap = data.teams[home].elo - data.teams[away].elo;
  if (gap === 0) return "The two teams are level on Elo rating, so home advantage matters most.";
  const [better, venue] = gap > 0 ? [home, "at home"] : [away, "away from home"];
  return `${fullName(better)} are rated ${Math.abs(gap)} Elo points higher and are playing ${venue}.`;
}

function buildForecast() {
  const panels = OUTCOMES.map(() => el("div", { className: "panel" },
    el("div", { className: "measure" }, el("p", { className: "who" }), el("p", { className: "chance" }))));
  $("forecast").replaceChildren(
    el("div", { className: "cloth" }, ...panels),
    el("div", { className: "detail" },
      el("p", { className: "reading" }),
      el("table", { className: "facts" }),
      el("p", { className: "fine", id: "asof" })));
  $("asof").textContent = `Ratings and form include results up to ${longDate(data.data_through)}. The per-game numbers cover each team’s last five league games. The model also uses the last five meetings and assumes both teams have had a week’s rest.`;
}

// Dress a panel in a club's colors. The draw belongs to nobody, so it stays gray.
function dress(panel, team) {
  const kit = team ? kitOf(team) : {};
  for (const key of ["a", "b", "on"]) {
    if (kit[key]) panel.style.setProperty(`--${key}`, kit[key]);
    else panel.style.removeProperty(`--${key}`);
  }
  panel.className = `panel ${kit.pattern ?? ""}`;
}

function showForecast() {
  const home = $("home").value, away = $("away").value;
  const probs = data.matchups[home][away];
  const pct = percents(probs);
  const teams = [home, null, away];

  document.querySelectorAll(".panel").forEach((panel, i) => {
    dress(panel, teams[i]);
    panel.style.setProperty("--p", probs[i]);
    panel.querySelector(".who").textContent = teams[i] ? `${teams[i]} win` : "Draw";
    panel.querySelector(".chance").replaceChildren(String(pct[i]), el("small", { textContent: "%" }));
  });
  $("home-shirt").replaceChildren(shirt(home));
  $("away-shirt").replaceChildren(shirt(away));
  $("home-name").textContent = fullName(home);
  $("away-name").textContent = fullName(away);

  const reverse = percents(data.matchups[away][home]);
  document.querySelector(".reading").textContent =
    `${ratingNote(home, away)} With the venues swapped, ${fullName(home)}’s chance of winning goes from ${pct[0]}% to ${reverse[2]}%.${favoriteNote(probs)}`;

  // Home on the left, away on the right, the better number marked.
  const H = data.teams[home], A = data.teams[away];
  const facts = [
    ["Elo rating", H.elo, A.elo, 0, 1],
    ["Points per game", H.form[0], A.form[0], 1, 1],
    ["Goals scored per game", H.form[1], A.form[1], 1, 1],
    ["Goals conceded per game", H.form[2], A.form[2], 1, -1],
  ];
  document.querySelector(".facts").replaceChildren(
    el("caption", { className: "visually-hidden", textContent: "Main inputs to the forecast" }),
    el("thead", { className: "visually-hidden" }, el("tr", {},
      el("th", { scope: "col", textContent: home }),
      el("th", { scope: "col", textContent: "Input" }),
      el("th", { scope: "col", textContent: away }))),
    el("tbody", {}, ...facts.map(([name, h, a, digits, sign]) => el("tr", {},
      el("td", { className: (h - a) * sign > 0 ? "better" : "", textContent: h.toFixed(digits) }),
      el("th", { scope: "row", textContent: name }),
      el("td", { className: (a - h) * sign > 0 ? "better" : "", textContent: a.toFixed(digits) })))));

  history.replaceState(null, "", `?${new URLSearchParams({ home, away })}`);
}

// A team can't play itself: picking the other side's team swaps the two.
let previous = {};
function onPick(event) {
  const other = event.target.id === "home" ? "away" : "home";
  if ($("home").value === $("away").value) $(other).value = previous[event.target.id];
  previous = { home: $("home").value, away: $("away").value };
  showForecast();
}

function startMatchup() {
  const teams = Object.keys(data.teams).sort((a, b) => fullName(a).localeCompare(fullName(b)));
  fillTeams($("home"), teams);
  fillTeams($("away"), teams);
  const query = new URLSearchParams(location.search);
  const valid = teams.includes(query.get("home")) && teams.includes(query.get("away")) && query.get("home") !== query.get("away");
  $("home").value = valid ? query.get("home") : "Liverpool";
  $("away").value = valid ? query.get("away") : "Man City";
  previous = { home: $("home").value, away: $("away").value };

  $("picker").addEventListener("submit", (e) => e.preventDefault());
  $("home").addEventListener("change", onPick);
  $("away").addEventListener("change", onPick);
  $("swap").disabled = false;
  $("swap").addEventListener("click", () => {
    [$("home").value, $("away").value] = [$("away").value, $("home").value];
    previous = { home: $("home").value, away: $("away").value };
    showForecast();
  });
  buildForecast();
  showForecast();
}

/* ---- Past forecasts ---- */

function showSummary() {
  const rows = [["Bookmaker (Bet365)", "market"], ["This model", "model"], ["Always the same guess", "baseline"]];
  const total = season.replay.length;
  $("summary").replaceChildren(...rows.map(([name, key]) => {
    const s = season.summary[key];
    return el("tr", { className: key === "model" ? "us" : "" },
      el("th", { scope: "row", textContent: name }),
      el("td", { textContent: `${s.correct} of ${total} (${(s.accuracy * 100).toFixed(1)}%)` }),
      el("td", { textContent: s.log_loss.toFixed(4) }));
  }));
}

function selectedMatches() {
  const team = $("team-filter").value, view = $("view-filter").value;
  let rows = season.replay.filter((m) => !team || m.home === team || m.away === team);
  if (view !== "shock") rows.reverse(); // stored oldest first
  if (view === "disagree") rows = rows.filter((m) => topIndex(m.model) !== topIndex(m.market));
  if (view === "shock") {
    const given = (m) => m.model[OUTCOMES.indexOf(m.result)];
    rows = [...rows].sort((a, b) => given(a) - given(b));
  }
  return rows;
}

function pickCells(probs, result) {
  const pct = percents(probs), top = topIndex(probs), actual = OUTCOMES.indexOf(result);
  return pct.map((p, i) => {
    const cell = el("div", { className: `pick${i === top ? " top" : ""}${i === actual ? " actual" : ""}`, textContent: p });
    if (i === actual) cell.append(el("span", { className: "visually-hidden", textContent: " (happened)" }));
    return el("td", {}, cell);
  });
}

function matchRow(m) {
  const date = new Date(m.date).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  const side = (team, goals, won) =>
    el("span", { className: won ? "side won" : "side" }, shirt(team), `${team} `, el("b", { textContent: goals }));
  return el("tr", {},
    el("th", { scope: "row" },
      el("span", { className: "sides" },
        side(m.home, m.score[0], m.result === "H"),
        side(m.away, m.score[1], m.result === "A")),
      el("time", { dateTime: m.date, textContent: date })),
    ...pickCells(m.model, m.result),
    el("td", { className: "gap" }),
    ...pickCells(m.market, m.result));
}

function showReplay() {
  const rows = selectedMatches();
  const right = (key) => rows.filter((m) => topIndex(m[key]) === OUTCOMES.indexOf(m.result)).length;
  $("replay-count").textContent = rows.length
    ? `${rows.length} ${rows.length === 1 ? "match" : "matches"}. The model’s top pick was right in ${right("model")}, the bookmaker’s in ${right("market")}.`
    : "No matches fit these filters. The model and bookmaker agreed on every game for this team.";
  $("replay-rows").replaceChildren(...rows.slice(0, shown).map(matchRow));
  $("replay").hidden = rows.length === 0;
  $("more").hidden = shown >= rows.length;
}

function showSeason() {
  const name = $("season-filter").value;
  season = data.seasons[name];
  const learned = `The model used here learned only from seasons up to ${season.trained_through}.`;
  $("season-note").replaceChildren(...withSeasons(name === data.season
    ? `${season.replay.length} matches so far. ${learned} I worked these forecasts out afterwards, but each one uses only results from before that match. It’s still a small sample, so the gap to the bookmaker could easily change.`
    : `A full season of ${season.replay.length} matches. ${learned} The bookmaker is a tough benchmark, and it came out slightly ahead.`));
  showSummary();

  const teams = [...new Set(season.replay.map((m) => m.home))].sort((a, b) => fullName(a).localeCompare(fullName(b)));
  const kept = $("team-filter").value;
  $("team-filter").replaceChildren(el("option", { value: "", textContent: "All teams" }));
  fillTeams($("team-filter"), teams);
  $("team-filter").value = teams.includes(kept) ? kept : "";
  shown = PAGE;
  showReplay();
}

function startReplay() {
  $("season-filter").append(...Object.keys(data.seasons).map((name) =>
    el("option", { value: name, textContent: name === data.season ? `${name} so far` : name })));
  $("season-filter").disabled = $("view-filter").disabled = false;
  $("season-filter").addEventListener("change", showSeason);
  for (const id of ["team-filter", "view-filter"]) {
    $(id).addEventListener("change", () => { shown = PAGE; showReplay(); });
  }
  $("more").addEventListener("click", () => { shown += 20; showReplay(); });
  showSeason();
}

fetch("data.json")
  .then((response) => {
    if (!response.ok) throw new Error(`data.json returned ${response.status}`);
    return response.json();
  })
  .then((json) => {
    data = json;
    startMatchup();
    startReplay();
  })
  .catch((error) => {
    console.error(error);
    $("forecast").replaceChildren(el("p", { className: "status", textContent: "The predictions didn’t load. Refresh the page to try again." }));
  });
