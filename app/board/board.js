// Draws the board and lets a person correct it. Rows and columns are counted as in the picture.
// A click is shown at once; Python then works out the new evaluation and this draws again.
// Python may be busy while a person goes on correcting. So every message carries all choices that
// Python hasn't confirmed yet, and those are put on top of whatever Python sends in the meantime.
const NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };
const nameOf = (piece) =>
  piece === "empty" ? "empty" : `${piece < "a" ? "white" : "black"} ${NAMES[piece.toLowerCase()]}`;

function make(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  if (tag === "button") element.type = "button";
  return element;
}

export default function (component) {
  const root = component.parentElement.querySelector(".root");
  root.memory ??= { row: 0, column: 0, share: null, waiting: [], lastId: 0 };
  // Never draw under an open picker: it would close in front of the person. It draws when closed.
  if (root.memory.open) root.memory.later = component;
  else draw(root, component);
  return () => root.memory.stopListening?.();
}

function draw(root, { data, parentElement, setTriggerValue }) {
  const { whiteBelow, page, pieces } = data;
  const memory = root.memory;
  memory.stopListening?.();
  const grid = data.grid.map((row) => [...row]);
  const check = data.check.map((row) => [...row]);
  memory.waiting = memory.waiting.filter((pick) => pick.id > data.done);
  for (const { row, column, piece } of memory.waiting) {
    grid[row][column] = piece;
    check[row][column] = false;
  }
  const countLeft = () => {
    const count = check.flat().filter(Boolean).length;
    return count ? `${count} left` : "";
  };
  const hadFocus = root.contains(parentElement.activeElement);
  const squares = [];
  let picker = null;

  const drawing = (piece) =>
    piece === "empty" ? "" : `<svg viewBox="0 0 45 45" aria-hidden="true">${pieces[piece]}</svg>`;
  const file = (c) => "abcdefgh"[whiteBelow ? c : 7 - c];
  const rank = (r) => (whiteBelow ? 8 - r : r + 1);
  const squareName = (r, c) => `${file(c)}${rank(r)}`;

  root.className = memory.waiting.length ? "root waiting" : "root";
  root.replaceChildren();
  const head = make("div", "head");
  const left = make("span", "left", countLeft());
  left.setAttribute("role", "status");
  head.append(make("h2", "", page.title), left);
  root.append(head);
  if (page.note) root.append(make("p", "note", page.note));

  const frame = make("div", "frame");
  const bar = make("div", "bar" + (whiteBelow ? "" : " turned") + (page.share === null ? " unknown" : ""));
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", page.share === null ? "No evaluation" : page.verdict);
  const white = make("i");
  bar.append(white);
  white.style.transform = `scaleY(${memory.share ?? page.share ?? 0.5})`;
  if (page.share !== null) {
    white.getBoundingClientRect(); // so that the bar moves from the old value to the new one
    requestAnimationFrame(() => (white.style.transform = `scaleY(${page.share})`));
    memory.share = page.share;
  }

  const board = make("div", "board");
  const table = make("div", "squares");
  table.setAttribute("role", "grid");
  table.setAttribute("aria-label", "Chessboard. Arrow keys move, Enter changes a square.");
  board.append(table);
  frame.append(bar, board);
  root.append(frame);

  function paint(r, c) {
    const square = squares[r][c];
    square.className = `square ${(r + c) % 2 ? "dark" : "light"}${check[r][c] ? " ask" : ""}`;
    square.innerHTML = drawing(grid[r][c]);
    square.setAttribute("aria-label",
      `${squareName(r, c)}, ${nameOf(grid[r][c])}${check[r][c] ? ", please check" : ""}`);
  }

  // One square is in the Tab order; the arrow keys move from there
  function remember(r, c) {
    squares[memory.row][memory.column].tabIndex = -1;
    memory.row = r;
    memory.column = c;
    squares[r][c].tabIndex = 0;
  }

  const focusSquare = (r, c) => squares[r][c].focus({ preventScroll: true });

  function removePicker() {
    const { r, c, box } = picker;
    picker = null;
    memory.open = false;
    box.remove();
    squares[r][c].classList.remove("open");
    squares[r][c].setAttribute("aria-expanded", "false");
  }

  function closePicker(giveFocusBack) {
    if (!picker) return;
    const { r, c } = picker;
    if (giveFocusBack) focusSquare(r, c);
    removePicker();
    const later = memory.later;
    memory.later = null;
    if (later) draw(root, later);
  }

  function choose(r, c, piece) {
    if (piece !== grid[r][c] || check[r][c]) {
      grid[r][c] = piece;
      check[r][c] = false;
      paint(r, c);
      left.textContent = countLeft();
      root.classList.add("waiting");
      // Always a higher number than before, also after the page has built this board anew
      memory.lastId = Math.max(Date.now(), memory.lastId + 1);
      memory.waiting.push({ id: memory.lastId, row: r, column: c, piece });
      setTriggerValue("pick", memory.waiting);
    }
    closePicker(true);
  }

  function openPicker(r, c) {
    if (picker && picker.r === r && picker.c === c) return closePicker(true);
    if (picker) removePicker();
    remember(r, c); // Safari doesn't focus a clicked button
    const now = grid[r][c];
    const box = make("div", "picker");
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-label", `${squareName(r, c)}: which piece is it?`);
    const options = make("div", "pieces");
    for (const piece of "KQRBNPkqrbnp") {
      const button = make("button", piece === now ? "now" : "");
      button.innerHTML = drawing(piece);
      button.setAttribute("aria-label", nameOf(piece));
      button.title = nameOf(piece);
      button.onclick = () => choose(r, c, piece);
      options.append(button);
    }
    const last = make("div", "last");
    if (now !== "empty") {
      const empty = make("button", "", "Empty square");
      empty.onclick = () => choose(r, c, "empty");
      last.append(empty);
    }
    if (check[r][c]) {
      const yes = make("button", "yes", now === "empty" ? "Yes, it's empty" : `Yes, a ${nameOf(now)}`);
      yes.onclick = () => choose(r, c, now);
      last.append(yes);
    }
    box.append(make("p", "", `${squareName(r, c)}: which piece is it?`), options, last);
    board.append(box);
    squares[r][c].classList.add("open");
    squares[r][c].setAttribute("aria-expanded", "true");
    picker = { r, c, box };
    memory.open = true;

    // Below the square in the upper half, above it in the lower half, never past the sides
    const size = board.clientWidth / 8;
    const wanted = (c + 0.5) * size - box.offsetWidth / 2;
    box.style.left = `${Math.max(0, Math.min(board.clientWidth - box.offsetWidth, wanted))}px`;
    if (r < 4) box.style.top = `${(r + 1) * size + 10}px`;
    else box.style.bottom = `${(8 - r) * size + 10}px`;
    (box.querySelector(".yes, .now") ?? options.firstChild).focus({ preventScroll: true });
    box.scrollIntoView({ block: "nearest" });
  }

  for (let r = 0; r < 8; r++) {
    const row = make("div", "row");
    row.setAttribute("role", "row");
    squares.push([]);
    for (let c = 0; c < 8; c++) {
      const square = make("button");
      square.setAttribute("role", "gridcell");
      square.setAttribute("aria-haspopup", "dialog");
      square.setAttribute("aria-expanded", "false");
      square.tabIndex = r === memory.row && c === memory.column ? 0 : -1;
      square.onfocus = () => remember(r, c);
      square.onclick = () => openPicker(r, c);
      squares[r].push(square);
      row.append(square);
      paint(r, c);
    }
    table.append(row);
    const rankLabel = make("span", "rank", String(rank(r)));
    rankLabel.style.top = `${r * 12.5 + 6.25}%`;
    const fileLabel = make("span", "file", file(r));
    fileLabel.style.left = `${r * 12.5 + 6.25}%`;
    rankLabel.ariaHidden = fileLabel.ariaHidden = "true";
    board.append(rankLabel, fileLabel);
  }

  table.onkeydown = (event) => {
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[event.key];
    if (!step) return;
    event.preventDefault();
    const inside = (n) => Math.max(0, Math.min(7, n));
    focusSquare(inside(memory.row + step[0]), inside(memory.column + step[1]));
  };
  root.onkeydown = (event) => {
    if (event.key === "Escape") closePicker(true);
  };

  const result = make("div", "result");
  result.append(make("h3", "", page.verdict));
  if (page.best) {
    const line = make("p", "", "Best move: ");
    line.append(make("b", "", page.best));
    if (page.then) line.append(make("span", "soft", ` then ${page.then}`));
    result.append(line);
  }
  if (page.hint) result.append(make("p", "soft", page.hint));
  if (page.fen) {
    const fen = make("div", "fen");
    const code = make("code", "", page.fen);
    const copy = make("button", "copy", "Copy FEN");
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(page.fen);
        copy.textContent = "Copied";
      } catch { // browsers only allow copying on https and localhost
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        copy.textContent = "Press Ctrl+C";
      }
      setTimeout(() => (copy.textContent = "Copy FEN"), 2000);
    };
    fen.append(code, copy);
    result.append(fen);
  }
  root.append(result);
  if (hadFocus) focusSquare(memory.row, memory.column);

  const outside = (event) => {
    const path = event.composedPath();
    if (picker && !path.includes(picker.box) && !path.includes(table)) closePicker(false);
  };
  document.addEventListener("pointerdown", outside);
  memory.stopListening = () => document.removeEventListener("pointerdown", outside);
}
