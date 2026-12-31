// Home kit colors, used to draw each club's shirt and forecast panel.
//   a  main color          on      text color that reads on it
//   b  second color        pattern "striped", or "hooped" for a contrasting trim band
//   sleeves  sleeve color, when it differs from the body
const KITS = {
  "Arsenal": { a: "#d8000c", on: "#fff", b: "#fff", pattern: "hooped", sleeves: "#fff" },
  "Aston Villa": { a: "#670e36", on: "#fff", b: "#95bfe5", pattern: "hooped", sleeves: "#95bfe5" },
  "Bournemouth": { a: "#111", on: "#fff", b: "#c4121a", pattern: "striped" },
  "Brentford": { a: "#d20515", on: "#fff", b: "#fff", pattern: "striped" },
  "Brighton": { a: "#0057b8", on: "#fff", b: "#fff", pattern: "striped" },
  "Burnley": { a: "#6c1d45", on: "#fff", b: "#99d6ea", pattern: "hooped", sleeves: "#99d6ea" },
  "Chelsea": { a: "#034694", on: "#fff" },
  "Coventry": { a: "#74c4ea", on: "#0b1f3a" },
  "Crystal Palace": { a: "#1b458f", on: "#fff", b: "#c4122e", pattern: "striped" },
  "Everton": { a: "#003399", on: "#fff", b: "#fff", pattern: "hooped" },
  "Fulham": { a: "#fff", on: "#111", b: "#111", pattern: "hooped" },
  "Hull": { a: "#111", on: "#f5a12d", b: "#f5a12d", pattern: "striped" },
  "Ipswich": { a: "#2b5bb5", on: "#fff", b: "#fff", pattern: "hooped", sleeves: "#fff" },
  "Leeds": { a: "#fff", on: "#1d428a", b: "#ffcd00", pattern: "hooped" },
  "Liverpool": { a: "#c8102e", on: "#fff" },
  "Man City": { a: "#6cabdd", on: "#0f1f3d" },
  "Man United": { a: "#d11f14", on: "#fff", b: "#111", pattern: "hooped" },
  "Newcastle": { a: "#111", on: "#fff", b: "#fff", pattern: "striped" },
  "Nott'm Forest": { a: "#cf0000", on: "#fff" },
  "Sunderland": { a: "#d3101f", on: "#fff", b: "#fff", pattern: "striped" },
  "Tottenham": { a: "#fff", on: "#132257", b: "#132257", pattern: "hooped" },
  "West Ham": { a: "#7a263a", on: "#fff", b: "#7fc4ea", pattern: "hooped", sleeves: "#7fc4ea" },
  "Wolves": { a: "#fdb913", on: "#111", b: "#111", pattern: "hooped" },
};
const kitOf = (team) => KITS[team] ?? { a: "#4d5360", on: "#fff" };

function shirt(team) {
  const kit = kitOf(team);
  const sleeve = kit.sleeves ?? kit.a;
  const extra =
    kit.pattern === "striped" ? `<path fill="${kit.b}" d="M9 6h2v15H9zM13 6h2v15h-2z"/>`
    : kit.pattern === "hooped" ? `<path fill="${kit.b}" d="M7 18h10v1.6H7z"/>` : "";
  const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  node.setAttribute("viewBox", "0 2 24 21");
  node.setAttribute("class", "shirt");
  node.setAttribute("aria-hidden", "true");
  node.innerHTML =
    `<path fill="${sleeve}" d="M7 4 1.5 8.5l3 4L7 10.6zM17 4l5.5 4.5-3 4L17 10.600z"/>` +
    `<path fill="${kit.a}" d="M7 4h2.300Q12 7.400 14.700 4H17v17H7z"/>${extra}` +
    `<path fill="none" stroke="#15171c" stroke-width=".9" stroke-linejoin="round" d="M7 4h2.300Q12 7.400 14.700 4H17l5.5 4.5-3 4L17 10.600V21H7V10.600L4.5 12.500l-3-4z"/>`;
  return node;
}
