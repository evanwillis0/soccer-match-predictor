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

// Whole-number percentages that always add up to 100.
function percents(probs) {
  const out = probs.map((p) => Math.floor(p * 100));
  const byRemainder = [0, 1, 2].sort((a, b) => (probs[b] * 100) % 1 - (probs[a] * 100) % 1);
  for (let i = 0; out[0] + out[1] + out[2] < 100; i++) out[byRemainder[i]]++;
  return out;
}
const topIndex = (probs) => probs.indexOf(Math.max(...probs));

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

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
  const outcomes = OUTCOMES.map(() =>
    el("div", { className: "outcome" }, el("div", { className: "box" }), el("p")));
  $("forecast").replaceChildren(
    el("div", { className: "bar" }, ...outcomes),
    el("p", { className: "reading" }),
    el("table", { className: "facts" }),
    el("p", { className: "fine", id: "asof" }),
  );
  const day = new Date(data.data_through).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  $("asof").textContent = `Ratings and form are from the end of the ${data.season} season (${day}), so they don’t include this season’s results or transfers. The per-game numbers cover each team’s last five league games. The model also uses the last five meetings and assumes both teams have had a week’s rest.`;
}

function showForecast() {
  const home = $("home").value, away = $("away").value;
  const probs = data.matchups[home][away];
  const pct = percents(probs), top = topIndex(probs);
  const labels = [`${home} win`, "Draw", `${away} win`];

  document.querySelectorAll(".outcome").forEach((node, i) => {
    node.style.setProperty("--p", probs[i]);
    node.classList.toggle("top", i === top);
    node.querySelector(".box").replaceChildren(el("span", {}, String(pct[i]), el("small", { textContent: "%" })));
    node.querySelector("p").textContent = labels[i];
  });

  const reverse = percents(data.matchups[away][home]);
  document.querySelector(".reading").textContent =
    `${ratingNote(home, away)} With the venues swapped, ${fullName(home)}’s chance of winning goes from ${pct[0]}% to ${reverse[2]}%.${favoriteNote(probs)}`;

  const H = data.teams[home], A = data.teams[away];
  const facts = [
    ["Elo rating", H.elo, A.elo],
    ["Points per game", H.form[0].toFixed(1), A.form[0].toFixed(1)],
    ["Goals scored per game", H.form[1].toFixed(1), A.form[1].toFixed(1)],
    ["Goals conceded per game", H.form[2].toFixed(1), A.form[2].toFixed(1)],
  ];
  document.querySelector(".facts").replaceChildren(
    el("thead", {}, el("tr", {},
      el("th", { scope: "col", textContent: "Main inputs" }),
      el("th", { scope: "col", textContent: home }),
      el("th", { scope: "col", textContent: away }))),
    el("tbody", {}, ...facts.map(([name, h, a]) => el("tr", {},
      el("th", { scope: "row", textContent: name }),
      el("td", { textContent: h }), el("td", { textContent: a })))));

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

/* ---- Test season replay ---- */

function showSummary() {
  const rows = [["Bookmaker (Bet365)", "market"], ["This model", "model"], ["Always the same guess", "baseline"]];
  const total = data.replay.length;
  $("summary").replaceChildren(...rows.map(([name, key]) => {
    const s = data.summary[key];
    return el("tr", { className: key === "model" ? "us" : "" },
      el("th", { scope: "row", textContent: name }),
      el("td", { textContent: `${s.correct} of ${total} (${(s.accuracy * 100).toFixed(1)}%)` }),
      el("td", { textContent: s.log_loss.toFixed(4) }));
  }));
}

function selectedMatches() {
  const team = $("team-filter").value, view = $("view-filter").value;
  let rows = data.replay.filter((m) => !team || m.home === team || m.away === team);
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
  const side = (team, goals, won) => el("span", { className: won ? "side won" : "side", textContent: `${team} ${goals}` });
  return el("tr", {},
    el("th", { scope: "row" },
      side(m.home, m.score[0], m.result === "H"), ", ",
      side(m.away, m.score[1], m.result === "A"),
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

function startReplay() {
  showSummary();
  const teams = Object.keys(data.teams).sort((a, b) => fullName(a).localeCompare(fullName(b)));
  fillTeams($("team-filter"), teams);
  $("view-filter").disabled = false;
  for (const id of ["team-filter", "view-filter"]) {
    $(id).addEventListener("change", () => { shown = PAGE; showReplay(); });
  }
  $("more").addEventListener("click", () => { shown += 20; showReplay(); });
  showReplay();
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
