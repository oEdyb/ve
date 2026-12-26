// Runs the script of play.html against a fake browser. usage: node play_page.js <play.html> <scenario>
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const tick = () => new Promise((r) => setImmediate(r));
const settle = async () => { for (let i = 0; i < 20; i++) await tick(); };

/* ---------- browser ---------- */
const requests = []; // { method, path, query, reply }
const media = [];    // every video URL loaded
let stream = null;
let mediaFails = false;
let stalled = null;  // video URL that never loads
let timers = [];     // { fn, ms }

class Emitter {
  constructor() { this.on = {}; }
  addEventListener(type, fn, opts) { (this.on[type] ??= []).push({ fn, once: !!opts?.once }); }
  emit(type, ev = {}) {
    const all = this.on[type] || [];
    this.on[type] = all.filter((l) => !l.once);
    for (const l of all) l.fn(ev);
  }
}

class Element extends Emitter {
  constructor(tag) {
    super();
    const classes = new Set();
    Object.assign(this, { tag, style: {}, dataset: {}, children: [], parts: {}, value: "", clientWidth: 100, clientHeight: 100 });
    this.classList = {
      add: (c) => classes.add(c), remove: (c) => classes.delete(c), contains: (c) => classes.has(c),
      toggle: (c, on = !classes.has(c)) => { if (on) classes.add(c); else classes.delete(c); return on; },
    };
  }
  querySelector(s) { return (this.parts[s] ??= new Element(s)); }
  querySelectorAll() { return []; }
  append(...n) { this.children.push(...n); }
  prepend(...n) { this.children.unshift(...n); }
  replaceChildren(...n) { this.children = n; }
  getAttribute(k) { return this[`_${k}`] ?? null; }
  removeAttribute(k) { delete this[`_${k}`]; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; }
  remove() {} load() {} pause() {} blur() {} focus() {}
  play() { return Promise.resolve(); }
  set src(url) {
    this._src = url;
    media.push(url);
    if (url === stalled) return;
    const type = mediaFails ? "error" : "loadeddata";
    setImmediate(() => this.emit(type));
  }
  get currentTime() { return this._t || 0; }
  set currentTime(t) { this._t = t; setImmediate(() => this.emit("seeked")); }
}

const ids = {};
const document = Object.assign(new Element("document"), {
  getElementById: (id) => (ids[id] ??= new Element(id)),
  createElement: (tag) => new Element(tag),
  body: new Element("body"),
  documentElement: new Element("html"),
});
function fetch(url, init = {}) {
  const { pathname: path, searchParams } = new URL(url, "http://stage");
  return new Promise((resolve, reject) => {
    const reply = (data, ok = true) => resolve({ ok, json: async () => data });
    init.signal?.addEventListener("abort", () => { request.aborted = true; reject(new Error("aborted")); });
    const request = { method: init.method || "GET", path, query: Object.fromEntries(searchParams), reply, drop: () => reject(new Error("Failed to fetch")) };
    requests.push(request);
  });
}
class EventSource extends Emitter {
  constructor() { super(); stream = this; }
  emit(type, ev) { if (type === "open") this.onopen(); if (type === "error") this.onerror(); super.emit(type, ev); }
}

const window = new Element("window");
const frames = new Map();
let frameId = 0;
const context = vm.createContext({
  document, window, fetch, EventSource, URL, URLSearchParams, console, AbortController, setTimeout: (fn, ms) => timers.push({ fn, ms }), clearTimeout() {}, CSS: { escape: String },
  addEventListener() {}, performance,
  requestAnimationFrame(fn) { frames.set(++frameId, fn); return frameId; }, cancelAnimationFrame(id) { frames.delete(id); }, ResizeObserver: class { observe() {} },
  location: { search: process.argv[4] || "", pathname: "/" }, history: { replaceState() {} }, navigator: {}, localStorage: { getItem: () => null, setItem() {} },
});

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*)<\/script>/)[1];
// Stub automatic drawing, keeping the real tick for explicit timeline checks.
const page = vm.runInContext(
  script.replace("const params =", "const renderTick = tick, renderNotes = drawNotes; drawAll = drawPicker = drawStatus = drawNotes = tick = () => {};\nconst params =") +
    "\n({ get A() { return A; }, get B() { return B; }, retarget, openCompare })",
  context,
);

/* ---------- server ---------- */
const snap = (rev, { ready = true, key = `k${rev}`, alt = null, current = true, sources } = {}) => ({
  rev, key, alt, fp: `f${rev}`, is_current: current, video_ready: ready, video_url: ready ? url(rev, key, alt) : null, sources,
  fps: 30, frames: 300, duration_s: 10, versions: ["main", "alt"], canvas: { width: 16, height: 9 },
});
const url = (rev, key = `k${rev}`, alt = null) => `/media/preview.mp4?key=${key}&rev=${rev}&alt=${alt || "main"}`;
const rendered = (rev, alt) => ({ ok: true, rev, fp: `f${rev}`, key: `k${rev}`, video_url: url(rev, `k${rev}`, alt) });
const wait = async () => { const due = timers.filter((t) => t.ms >= 10000); timers = []; for (const t of due) t.fn(); await settle(); };
const drop = async (request) => { request.drop(); await settle(); };
const files = (rev, sources) => stream.emit("rev", { data: JSON.stringify({ rev, fp: `f${rev}`, sources }) });
const announce = (rev) => stream.emit("rev", { data: JSON.stringify({ rev, fp: `f${rev}` }) });
const sent = (path) => requests.filter((r) => r.path === path);
const diffs = () => sent("/api/diff");
const comparison = (a, b) => ({
  a: snap(a), b: snap(b), counts: { cuts: "~1" }, duration_delta_s: 0, changed_spans: [{ start_s: 2, side: "both" }],
});
const logs = () => sent("/api/log");
const historyPage = (rev) => ({ head_rev: rev, entries: [{ rev }, { rev: rev - 1 }] });
const states = () => sent("/api/state");
const renders = () => sent("/api/render");
const answer = async (request, data, ok) => { request.reply(data, ok); await settle(); };
const open = async (rev = 1, opts) => { await answer(states()[0], snap(rev, opts)); };

async function openComments() {
  await open();
  const comments = ["c1", "c2", "c3", "c4"].map((id, i) => ({
    id, status: i === 3 ? "resolved" : "open", frame: i * 30, time_s: i, replies: [], text: id,
  }));
  page.B.notes = { comments };
  const rows = document.getElementById("rows");
  rows.contains = () => false;
  rows.querySelector = (selector) => {
    const row = rows.children.find((r) => selector.includes(`[data-id="${r.dataset.id}"]`));
    if (row && selector.startsWith("textarea")) return row.children.find((child) => child.tag === "textarea");
    if (row) {
      row.replaceWith = (next) => { rows.children[rows.children.indexOf(row)] = next; };
      row.scrollIntoView = () => {};
    }
    return row;
  };
  const run = (code) => vm.runInContext(code, context);
  const lane = document.getElementById("l-notes");
  Object.defineProperty(lane, "innerHTML", {
    set(html) {
      lane.children = Array.from(html.matchAll(/class="note ([^"]*)"[^>]*data-note="([^"]+)"/g), ([, classes, id]) => {
        const marker = new Element("div");
        marker.dataset.note = id;
        marker.classList.toggle("sel", classes.split(" ").includes("sel"));
        return marker;
      });
    },
  });
  lane.querySelector = (selector) => lane.children.find((m) => selector === `[data-note="${m.dataset.note}"]`) ?? null;
  run("B.notes.on = snapId(B.S); drawNotes = renderNotes; drawNotes(); selectNote('c1')");
  const checkSelection = (...expected) => {
    const rowIds = (predicate) => Array.from(rows.children).filter(predicate).map((r) => r.dataset.id);
    assert.deepEqual(rowIds((r) => r.className.split(" ").includes("sel")), expected);
    assert.deepEqual(rowIds((r) => r.children.some((child) => child.tag === "textarea")), expected);
    assert.deepEqual(lane.children.filter((m) => m.classList.contains("sel")).map((m) => m.dataset.note), expected);
  };
  checkSelection("c1");
  return { rows, comments, run, checkSelection };
}

async function replyAcrossPanes(ok, id = "c5", empty = false) {
  const { rows, run, checkSelection } = await openComments();
  await page.openCompare({ alt: null, rev: 2 });
  await answer(states().at(-1), snap(2, { current: false }));
  run("selectNote('c4')");
  rows.children[0].children.at(-1).value = "first reply";
  rows.children[0].children.at(-1).onkeydown({ key: "Enter", preventDefault() {} });
  run("activate(A)");
  page.A.notes = { comments: [{ ...page.B.notes.comments[3], id }] };
  run("A.notes.on = snapId(A.S); drawNotes(); selectNote(A.notes.comments[0].id)");
  const box = rows.children[0].children.at(-1);
  document.activeElement = box;
  if (!empty) {
    box.value = "unfinished reply";
    box.oninput();
  }
  await answer(sent("/api/comments/c4/reply")[0], { ok, error: "offline" }, ok);
  await answer(sent("/api/comments").at(-1), { comments: [] });
  assert.equal(ids["f-resolved"].classList.contains("on"), true);
  checkSelection(id);
  assert.equal(rows.children[0].children.at(-1), box);
  if (empty) {
    assert.equal(box.value, "first reply");
    box.value += "!";
    box.oninput();
    assert.equal(run("replies.get('c4')"), "first reply!");
    return;
  }
  assert.equal(box.value, "unfinished reply");
  if (!ok) assert.equal(run("replies.get('c4')"), id === "c4" ? "unfinished reply" : "first reply");
  if (!ok && id === "c4") {
    assert.match(ids.toast.children[0], /offline/);
    context.navigator.clipboard = { writeText: async () => { throw new Error("blocked"); } };
    ids.toast.children[1].onclick({ stopPropagation() {} });
    await settle();
    assert.equal(ids.toast.children[2].value, "first reply");
    assert.equal(box.value, "unfinished reply");
    let copied;
    context.navigator.clipboard = { writeText: async (text) => { copied = text; } };
    const copy = ids.toast.children[1];
    assert.equal(copy.textContent, "Copy text");
    copy.onclick({ stopPropagation() {} });
    assert.equal(copied, "first reply");
  }
}

const scenarios = {
  async resolved_reply_preserves_another_revision_draft() {
    await replyAcrossPanes(true);
  },

  async failed_reply_preserves_another_revision_draft() {
    await replyAcrossPanes(false);
  },

  async failed_reply_restores_visible_text_in_an_empty_box_on_the_other_revision() {
    await replyAcrossPanes(false, "c4", true);
  },

  async failed_reply_does_not_overwrite_newer_text_on_the_same_note() {
    await replyAcrossPanes(false, "c4");
  },

  async resolved_reply_still_reopens_the_selected_thread() {
    const { rows, run, checkSelection } = await openComments();
    run("selectNote('c4')");
    rows.children[0].children.at(-1).value = "reopen";
    rows.children[0].children.at(-1).onkeydown({ key: "Enter", preventDefault() {} });
    await answer(sent("/api/comments/c4/reply")[0], { ok: true });
    await answer(sent("/api/comments").at(-1), { comments: [{ ...page.B.notes.comments[3], status: "open" }] });
    assert.equal(ids["f-open"].classList.contains("on"), true);
    checkSelection("c4");
  },

  async retarget_clears_comment_selection_even_if_reload_fails() {
    const { run, checkSelection } = await openComments();
    page.retarget(page.B, { alt: null, rev: null });
    await drop(states().at(-1));
    run("selectNote('c2')");
    checkSelection("c2");
    page.retarget(page.B, { alt: null, rev: null });
    checkSelection();
  },

  async selecting_open_comment_while_saved_comments_reload() {
    const { run, checkSelection } = await openComments();
    run("selectNote('c4'); draft = { pane: B, snap: B.S, frame: 0, x: 0, y: 0 }; $('c-text').value = 'new'");
    const saving = run("saveComment()");
    await answer(sent("/api/comments").at(-1), { ok: true, comment: { id: "c5" } });
    const refresh = sent("/api/comments").at(-1);
    assert.equal(refresh.method, "GET");
    assert.equal(ids["f-open"].classList.contains("on"), true);
    run("selectNote('c2')");
    checkSelection("c2");
    await drop(refresh);
    await saving;
    checkSelection("c2");
  },

  async saving_on_inactive_pane_preserves_focused_resolved_reply() {
    const { rows, run, checkSelection } = await openComments();
    await page.openCompare({ alt: null, rev: 2 });
    await answer(states().at(-1), snap(2, { current: false }));
    run("draft = { pane: B, snap: B.S, frame: 0, x: 0, y: 0 }; $('c-text').value = 'new'");
    const saving = run("saveComment()");
    const post = sent("/api/comments").at(-1);
    assert.equal(post.method, "POST");
    run("activate(A); A.notes = { ...B.notes, on: snapId(A.S) }; drawNotes(); selectNote('c4')");
    const box = rows.children[0].children.at(-1);
    document.activeElement = box;
    box.value = "unfinished reply";
    box.oninput();
    await answer(post, { ok: true, comment: { id: "c5" } });
    assert.equal(ids["f-resolved"].classList.contains("on"), true);
    await answer(sent("/api/comments").at(-1), { ok: true, comments: [] });
    await saving;
    checkSelection("c4");
    assert.equal(rows.children[0].children.at(-1), box);
    assert.equal(document.activeElement, box);
    assert.equal(box.value, "unfinished reply");
  },

  async selecting_a_missing_row_restores_the_list() {
    const { rows, run, checkSelection } = await openComments();
    rows.children.splice(1, 1);
    run("selectNote('c2')");
    checkSelection("c2");
  },

  async comment_jumps_keep_unrelated_rows_and_restore_drafts() {
    const { rows, comments, run } = await openComments();
    const untouched = rows.children[2];
    const box = rows.children[0].children.at(-1);
    box.value = "draft";
    box.oninput();
    run("jump(1)");
    assert.equal(run("frameAt(B.S, T)"), 30);
    assert.equal(rows.children[2], untouched);
    assert.equal(rows.children[0].children.at(-1).tag, "div");
    assert.equal(rows.children[1].children.at(-1).tag, "textarea");
    assert.equal(ids["l-notes"].querySelector('[data-note="c2"]').classList.contains("sel"), true);
    run("jump(-1)");
    assert.equal(run("frameAt(B.S, T)"), 0);
    assert.equal(rows.children[0].children.at(-1).value, "draft");
    assert.equal(ids["l-notes"].querySelector('[data-note="c2"]').classList.contains("sel"), false);
    run("selectNote('c4'); selectNote('missing')");
    assert.deepEqual(Array.from(rows.children, (r) => r.dataset.id), ["c4"]);
    comments[0].text = "updated";
    run("selectNote('c1')");
    assert.equal(rows.children[0].children[1].textContent, "updated");
  },

  async transport_only_schedules_while_playing() {
    await open();
    assert.equal(frames.size, 0);
    ids["t-play"].onclick();
    assert.equal(frames.size, 1);
    vm.runInContext("shuttleTo(1); shuttleTo(1)", context);
    assert.equal(frames.size, 1);
    const advance = () => {
      const [id, fn] = frames.entries().next().value;
      frames.delete(id);
      fn(performance.now());
    };
    advance();
    assert.equal(frames.size, 1);
    vm.runInContext("shuttleTo(-1)", context);
    assert.equal(frames.size, 1);
    vm.runInContext("shuttleTo(1)", context);
    assert.equal(frames.size, 1);
    ids["t-play"].onclick();
    assert.equal(frames.size, 0);
    ids["t-play"].onclick();
    vm.runInContext("T = 10", context);
    advance();
    assert.equal(frames.size, 0);
  },

  async timeline_reuses_badges_between_exact_boundaries() {
    await open();
    const item = (id, start_s, end_s) => ({ id, start_s, end_s, label: id });
    const S = page.B.S;
    S.shots = [item("first", 0, 1.01), item("last", 1.01, 10)];
    S.tracks = { a: [item("late", 1.02, 2), item("early", 0, 1.02)] };
    let writes = 0, badges;
    Object.defineProperty(document.getElementById("active"), "innerHTML", {
      set(value) { writes++; badges = value; },
    });
    const show = (t, cut, badge) => {
      vm.runInContext(`T = ${t}; renderTick()`, context);
      assert.equal(ids.cutnow.textContent, cut);
      assert.equal(badges.match(/>(.*?)<\/span>/)?.[1], badge);
    };
    show(1, "first", "early");
    show(1.005, "first", "early");
    assert.equal(writes, 1);
    show(1.01, "last", "early");
    show(1.02, "last", "late");
    show(2, "last", undefined);
    show(1, "first", "early");
    page.B.S = { ...S, shots: [], tracks: { a: [item("new", 0, 3)] } };
    show(1, "k—", "new");
  },

  async reopening_storyboard_retries_after_worker_recovery() {
    await open(1);
    page.B.S.storyboard_url = "/media/storyboard.jpg?key=k1";
    ids["b-board"].onclick();
    ids["b-board"].onclick();
    ids["b-board"].onclick();
    assert.equal(media.filter((u) => u.startsWith("/media/storyboard.jpg")).length, 2);
  },

  async open_fetches_state_once() {
    announce(1); // the event stream opens faster than the state is computed
    await open(1);
    assert.equal(states().length, 1);
    assert.deepEqual(media, [url(1)]);
  },

  async revision_during_first_state_is_not_lost() {
    announce(2);
    await open(1);
    assert.equal(page.B.S.rev, 1); // shown first
    assert.equal(states().length, 2);
    await answer(states()[1], snap(2));
    assert.equal(page.B.S.rev, 2);
    assert.equal(states().length, 2);
  },

  async failed_state_retries_for_an_announced_revision() {
    announce(2);
    await answer(states()[0], { ok: false, error: "broken" }, false);
    await answer(states()[1], snap(2));
    assert.equal(page.B.S.rev, 2);
  },

  async slow_state_still_shows_pictures() {
    await open(1);
    announce(2);
    for (let rev = 2; rev < 7; rev++) { // a newer edit always lands before the reply
      announce(rev + 1);
      await answer(states()[rev - 1], snap(rev));
      assert.equal(page.B.S.rev, rev);
    }
  },

  async slow_state_does_not_render_a_stale_snapshot() {
    await open(1);
    announce(2);
    announce(3);
    await answer(states()[1], snap(2, { ready: false }));
    assert.equal(renders().length, 0);
    await answer(states()[2], snap(3, { ready: false }));
    assert.deepEqual(renders().map((r) => r.query.fp), ["f3"]);
  },

  async burst_renders_first_and_newest_only() {
    await open(1);
    for (let rev = 2; rev < 10; rev++) {
      announce(rev);
      await answer(states().at(-1), snap(rev, { ready: false }));
    }
    assert.deepEqual(renders().map((r) => r.query.fp), ["f2"]);
    await answer(renders()[0], rendered(2));
    assert.deepEqual(renders().map((r) => r.query.fp), ["f2", "f9"]);
    await answer(renders()[1], rendered(9));
    assert.equal(page.B.S.rev, 9);
    assert.deepEqual(media, [url(1), url(9)]);
    assert.equal(page.B.message, null);
  },

  async lost_render_does_not_block_the_next() {
    await open(1, { ready: false });
    announce(2);
    await answer(states()[1], snap(2, { ready: false }));
    renders()[0].drop();
    await settle();
    assert.equal(renders().length, 2);
    await answer(renders()[1], rendered(2));
    assert.equal(page.B.S.rev, 2);
  },

  async undo_during_render_keeps_the_restored_picture() {
    await open(1);
    announce(2);
    await answer(states()[1], snap(2, { ready: false }));
    announce(3);
    await answer(states()[2], snap(3, { key: "k1" }));
    await answer(renders()[0], rendered(2));
    assert.equal(page.B.S.rev, 3);
    assert.deepEqual(media, [url(1)]);
  },

  async branch_switch_during_render() {
    await open(1, { ready: false });
    page.retarget(page.B, { alt: "alt", rev: null });
    await answer(states()[1], snap(1, { ready: false, alt: "alt" }));
    assert.equal(renders().length, 1);
    await answer(renders()[0], rendered(1)); // main, no longer wanted
    assert.deepEqual(media, []);
    assert.equal(renders()[1].query.alt, "alt");
    await answer(renders()[1], rendered(1, "alt"));
    assert.deepEqual(media, [url(1, "k1", "alt")]);
  },

  async revision_switch_drops_the_waiting_render() {
    await open(3, { ready: false });
    announce(4);
    await answer(states()[1], snap(4, { ready: false }));
    page.retarget(page.B, { alt: null, rev: 2 });
    await answer(renders()[0], rendered(3));
    await answer(states()[2], snap(2, { current: false }));
    assert.equal(renders().length, 1);
    assert.equal(page.B.S.rev, 2);
    announce(5);
    await settle();
    assert.equal(states().length, 3); // a pinned revision does not follow edits
  },

  async late_state_for_an_old_target_is_dropped() {
    page.retarget(page.B, { alt: "alt", rev: null });
    announce(1);
    await answer(states()[1], snap(1, { alt: "alt" }));
    await answer(states()[0], snap(1));
    assert.equal(page.B.S.alt, "alt");
    assert.equal(states().length, 2);
    announce(2);
    assert.equal(states().length, 3); // still listening
  },

  async late_history_cannot_undo_a_restore() {
    await open(4);
    announce(4);
    announce(2);
    await answer(states().at(-1), snap(2));
    await answer(logs()[1], historyPage(2));
    await answer(logs()[0], historyPage(4));
    await page.openCompare();
    assert.equal(page.A.target.rev, 1);
  },

  async compare_follows_a_superseding_history_request() {
    await open(2);
    page.openCompare();
    announce(3);
    await answer(states().at(-1), snap(3));
    await answer(logs()[0], historyPage(2));
    assert.equal(page.A, null);
    await answer(logs()[1], historyPage(3));
    assert.equal(page.A.target.rev, 2);
  },

  async compare_shares_history_after_a_stalled_refresh() {
    await open(3);
    announce(3);
    await wait();
    assert.equal(logs()[0].aborted, true);
    announce(3);
    page.openCompare();
    assert.equal(logs().length, 2);
    await answer(logs()[1], historyPage(3));
    assert.equal(page.A.target.rev, 2);
  },

  async failed_history_does_not_compare_against_a_removed_revision() {
    await open(4);
    announce(4);
    await answer(logs()[0], historyPage(4));
    announce(2);
    await answer(states().at(-1), snap(2));
    page.openCompare();
    await drop(logs()[1]);
    assert.equal(page.A, null);
    const retry = ids.toast.children[1];
    assert.equal(retry.textContent, "Retry");
    retry.onclick({ stopPropagation() {} });
    await answer(logs()[2], historyPage(2));
    assert.equal(page.A.target.rev, 1);
  },

  async retarget_discards_a_late_comparison_even_if_loading_fails() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    page.retarget(page.A, { alt: null, rev: 2 });
    await drop(states().at(-1));
    await answer(diffs().at(-1), comparison(1, 3));
    assert.equal(vm.runInContext("diff", context), null);
    assert.equal(ids.diff.textContent, "diff unavailable");
  },

  async failed_reference_stays_unavailable_across_live_edits() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await drop(states().at(-1));
    assert.equal(ids.diff.textContent, "diff unavailable");
    announce(4);
    await answer(states().at(-1), snap(4));
    assert.equal(page.B.S.rev, 4);
    assert.equal(diffs().length, 0);
    assert.equal(ids.diff.textContent, "diff unavailable");
    page.retarget(page.A, { alt: null, rev: 2 });
    await answer(states().at(-1), snap(2, { current: false }));
    await answer(diffs().at(-1), comparison(2, 4));
    assert.equal(ids.diff.textContent, "cuts ~1");
  },

  async restoring_the_same_project_recovers_a_failed_live_comparison() {
    await open(3, { ready: false });
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    await answer(diffs().at(-1), comparison(1, 3));
    stream.emit("rev", { data: JSON.stringify({ rev: -1, fp: "" }) });
    await answer(states().at(-1), { error: "Missing ve.json" }, false);
    await answer(renders()[0], rendered(3));
    assert.equal(page.B.S, null);
    assert.equal(ids.diff.textContent, "diff unavailable");
    const count = states().length;
    announce(3);
    assert.equal(states().length, count + 1);
    states().at(-1).reply(snap(3));
    await tick(); // State accepted, but loadeddata has not fired yet.
    assert.equal(page.B.S.rev, 3);
    assert.ok(!page.B.loading && !page.B.video);
    announce(3);
    assert.equal(states().length, count + 1);
    await answer(diffs().at(-1), comparison(1, 3));
    assert.ok(page.B.video && !page.B.failed);
    assert.equal(page.A.S.rev, 1);
    assert.equal(ids.diff.textContent, "cuts ~1");
    announce(3);
    assert.equal(states().length, count + 1);
    assert.equal(renders().length, 1);
  },

  async failed_video_mount_can_still_retry_the_same_fingerprint() {
    mediaFails = true;
    await open(3);
    assert.ok(page.B.failed && !page.B.video);
    mediaFails = false;
    announce(3);
    assert.equal(states().length, 2);
    await answer(states()[1], snap(3));
    assert.ok(page.B.video && !page.B.failed);
    assert.equal(renders().length, 0);
  },

  async restored_project_retries_once_per_announcement_after_failure() {
    await open(3);
    const picture = page.B.video;
    stream.emit("rev", { data: JSON.stringify({ rev: -1, fp: "" }) });
    await drop(states().at(-1));
    announce(3);
    assert.equal(states().length, 3);
    await drop(states().at(-1));
    await wait();
    assert.equal(states().length, 3);
    assert.equal(page.B.video, picture);
    announce(3);
    await answer(states().at(-1), snap(3));
    assert.ok(!page.B.failed);
    assert.equal(states().length, 4);
    assert.equal(renders().length, 0);
  },

  async failed_background_refresh_preserves_pending_comparison() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    const pending = diffs().at(-1);
    announce(4);
    await drop(states().at(-1));
    assert.equal(page.B.S.rev, 3);
    assert.equal(diffs().at(-1), pending);
    await answer(pending, comparison(1, 3));
    assert.equal(ids.diff.textContent, "cuts ~1");
    vm.runInContext("jump(1)", context);
    assert.equal(vm.runInContext("Math.floor(T * 30)", context), 60);
  },

  async failed_active_branch_reselection_keeps_picture_without_pending_diff() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    await answer(diffs().at(-1), comparison(1, 3));
    const picture = page.B.video;
    const count = diffs().length;
    page.retarget(page.B, { alt: null, rev: null });
    await drop(states().at(-1));
    assert.ok(picture && page.B.video === picture);
    assert.equal(diffs().length, count);
    assert.equal(ids.diff.textContent, "diff unavailable");
    announce(4);
    await answer(states().at(-1), snap(4));
    await answer(diffs().at(-1), comparison(1, 4));
    assert.equal(ids.diff.textContent, "cuts ~1");
  },

  async failed_render_after_reselection_does_not_leave_comparison_pending() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    await answer(diffs().at(-1), comparison(1, 3));
    const picture = page.B.video;
    const count = diffs().length;
    page.retarget(page.B, { alt: null, rev: null });
    await answer(states().at(-1), snap(4, { ready: false }));
    await drop(renders().at(-1));
    assert.equal(page.B.S.rev, 3);
    assert.equal(page.B.video, picture);
    assert.equal(diffs().length, count);
    assert.equal(ids.diff.textContent, "diff unavailable");
    announce(5);
    await answer(states().at(-1), snap(5));
    assert.equal(ids.diff.textContent, "comparing");
    await answer(diffs().at(-1), comparison(1, 5));
    assert.equal(ids.diff.textContent, "cuts ~1");
  },

  async failed_video_after_reselection_does_not_leave_comparison_pending() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    page.retarget(page.B, { alt: null, rev: null });
    mediaFails = true;
    await answer(states().at(-1), snap(4));
    assert.equal(page.B.S.rev, 3);
    assert.equal(ids.diff.textContent, "diff unavailable");
  },

  async historical_reselection_waiting_for_manual_render_is_not_comparing() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    page.retarget(page.A, { alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false, ready: false }));
    assert.equal(renders().length, 0);
    assert.equal(ids.diff.textContent, "diff unavailable");
  },

  async live_comparison_only_navigates_the_displayed_revisions() {
    await open(2);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    await answer(diffs().at(-1), comparison(1, 2));
    assert.equal(ids.diff.textContent, "cuts ~1");
    announce(3);
    await answer(states().at(-1), snap(3));
    vm.runInContext("jump(1)", context);
    assert.equal(vm.runInContext("Math.floor(T * 30)", context), 0);
    await answer(diffs().at(-1), comparison(1, 4)); // live head advanced again before the server read it
    assert.equal(vm.runInContext("diff", context), null);
    announce(4);
    await answer(states().at(-1), snap(4));
    await answer(diffs().at(-1), comparison(1, 4));
    vm.runInContext("jump(1)", context);
    assert.equal(vm.runInContext("Math.floor(T * 30)", context), 60);
  },

  async mounting_rendered_video_keeps_the_completed_comparison() {
    await open(3, { ready: false });
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false, ready: false }));
    await answer(diffs().at(-1), comparison(1, 3));
    assert.equal(ids.diff.textContent, "cuts ~1");
    await answer(renders()[0], rendered(3));
    assert.ok(page.B.video);
    assert.equal(ids.diff.textContent, "cuts ~1");
    assert.equal(diffs().length, 1);
    vm.runInContext("jump(1)", context);
    assert.equal(vm.runInContext("Math.floor(T * 30)", context), 60);
  },

  async mounting_ready_video_keeps_the_pending_comparison() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    assert.equal(diffs().length, 1);
    await answer(diffs()[0], comparison(1, 3));
    assert.equal(ids.diff.textContent, "cuts ~1");
  },

  async mounting_rendered_video_retries_a_failed_comparison() {
    await open(3, { ready: false });
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false, ready: false }));
    await drop(diffs()[0]);
    assert.equal(ids.diff.textContent, "diff unavailable");
    await answer(renders()[0], rendered(3));
    assert.equal(diffs().length, 2);
    await answer(diffs()[1], comparison(1, 3));
    assert.equal(ids.diff.textContent, "cuts ~1");
  },

  async compare_panes_render_independently() {
    await open(1);
    page.openCompare({ alt: "alt", rev: null });
    await answer(states()[1], snap(1, { alt: "alt" }));
    announce(2);
    await answer(states()[2], snap(2, { ready: false, alt: "alt" }));
    await answer(states()[3], snap(2, { ready: false }));
    assert.deepEqual(renders().map((r) => r.query.alt), ["alt", "main"]);
    await answer(renders()[1], rendered(2));
    assert.deepEqual([page.A.S.rev, page.B.S.rev], [1, 2]);
    await answer(renders()[0], rendered(2, "alt"));
    assert.deepEqual([page.A.S.rev, page.B.S.rev], [2, 2]);
  },

  async stale_render_reloads_the_state() {
    await open(1, { ready: false });
    await answer(renders()[0], { ok: false, code: "STALE_TARGET", error: "changed" }, false);
    await answer(states()[1], snap(2));
    assert.equal(page.B.S.rev, 2);
    announce(2);
    assert.equal(states().length, 2);
  },

  async same_render_key_keeps_the_video() {
    await open(1);
    const { video } = page.B;
    announce(2);
    await answer(states()[1], snap(2, { key: "k1" }));
    assert.equal(page.B.video, video);
    assert.equal(page.B.S.rev, 2);
    assert.deepEqual(media, [url(1)]);
  },

  async replaced_source_renders_the_live_picture_again() {
    await open(1, { sources: "s1" });
    files(1, "s1");
    await settle();
    assert.equal(states().length, 1);
    files(1, "s2"); // same project file, a source file replaced under it
    await settle();
    assert.equal(states().length, 2);
    await answer(states()[1], snap(1, { key: "k1b", ready: false, sources: "s2" }));
    await answer(renders()[0], { ...rendered(1), key: "k1b", video_url: url(1, "k1b") });
    assert.deepEqual(media, [url(1), url(1, "k1b")]);
    files(1, "s2");
    await settle();
    assert.equal(states().length, 2);
  },

  async source_replaced_before_the_first_event_is_picked_up() {
    await open(1, { sources: "s1" });
    files(1, "s2"); // the stream opens after the state was read
    await settle();
    assert.equal(states().length, 2);
  },

  async source_replaced_while_the_first_state_loads_is_picked_up() {
    files(1, "s2");
    await open(1, { sources: "s1" });
    assert.equal(page.B.S.rev, 1); // shown first
    assert.equal(states().length, 2);
    await answer(states()[1], snap(1, { sources: "s2" }));
    assert.equal(states().length, 2);
  },

  async unchanged_sources_during_the_first_state_fetch_it_once() {
    files(1, "s1");
    await open(1, { sources: "s1" });
    assert.equal(states().length, 1);
  },

  async source_replaced_while_disconnected_is_picked_up_on_reconnect() {
    await open(1, { sources: "s1" });
    files(1, "s1");
    stream.emit("error");
    stream.emit("open");
    files(1, "s2");
    await settle();
    assert.equal(states().length, 2);
  },

  async replaced_source_reloads_only_the_live_side() {
    await open(2, { sources: "s1" });
    page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    const pinned = page.A.S;
    files(2, "s1");
    await settle();
    const before = states().length;
    files(2, "s2");
    await settle();
    assert.equal(states().length, before + 1);
    assert.equal(states().at(-1).query.rev, undefined);
    assert.equal(page.A.S, pinned);
  },

  async replaced_source_waits_for_an_open_comment_draft() {
    await open(1, { sources: "s1" });
    const { video } = page.B;
    vm.runInContext("draft = { pane: B, snap: B.S, frame: 0, x: 0, y: 0 }", context);
    files(1, "s2");
    await settle();
    await answer(states()[1], snap(1, { key: "k1b", ready: false, sources: "s2" }));
    await answer(renders()[0], { ...rendered(1), key: "k1b", video_url: url(1, "k1b") });
    assert.equal(page.B.video, video); // the picture under the draft stays
    assert.ok(page.B.held);
  },

  async pruned_preview_is_rendered_and_loaded_again() {
    await open(1);
    announce(2);
    await answer(states()[1], snap(2, { key: "k1", ready: false }));
    await answer(renders()[0], { ...rendered(2), key: "k1", video_url: url(2, "k1") });
    assert.deepEqual(media, [url(1), url(2, "k1")]);
    page.B.video.emit("error"); // pruned again while it was open
    assert.equal(page.B.video, null);
    page.B.cover.children.at(-1).onclick({ stopPropagation() {} }); // Retry
    await answer(renders()[1], { ...rendered(2), key: "k1", video_url: url(2, "k1") });
    assert.equal(media.length, 3);
    assert.ok(page.B.video && !page.B.message);
  },

  async reconnect_replaces_a_hung_comparison_without_a_revision_change() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    const old = diffs().at(-1);
    const count = diffs().length;
    stream.emit("error");
    stream.emit("open");
    announce(3);
    assert.equal(diffs().length, count + 1);
    assert.ok(old.aborted);
    await answer(diffs().at(-1), comparison(1, 3));
    await answer(old, { ...comparison(1, 3), identical: true });
    assert.equal(ids.diff.textContent, "cuts ~1");
    stream.emit("error");
    stream.emit("open");
    assert.equal(diffs().length, count + 1);
  },

  async reconnect_ignores_a_comparison_already_queued_for_delivery() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    stream.emit("error");
    diffs().at(-1).reply({ ...comparison(1, 3), identical: true });
    stream.emit("open");
    await settle();
    assert.equal(ids.diff.textContent, "comparing");
    await answer(diffs().at(-1), comparison(1, 3));
    assert.equal(ids.diff.textContent, "cuts ~1");
  },

  async stalled_comparison_times_out_and_recovers_on_reconnect() {
    await open(3);
    await page.openCompare({ alt: null, rev: 1 });
    await answer(states().at(-1), snap(1, { current: false }));
    const count = diffs().length;
    stream.emit("error");
    await wait();
    assert.equal(ids.diff.textContent, "diff unavailable");
    assert.ok(diffs().at(-1).aborted);
    assert.equal(diffs().length, count);
    stream.emit("open");
    assert.equal(diffs().length, count + 1);
    await answer(diffs().at(-1), comparison(1, 3));
    assert.equal(ids.diff.textContent, "cuts ~1");
  },

  async reconnect_retries_a_lost_render() {
    await open(1, { ready: false });
    stream.emit("error");
    renders()[0].drop();
    await settle();
    assert.equal(page.B.message.text, "Failed to fetch");
    stream.emit("open");
    announce(1); // same snapshot as before
    await answer(states()[1], snap(1, { ready: false }));
    await answer(renders()[1], rendered(1));
    assert.equal(states().length, 2);
    assert.ok(page.B.video && !page.B.message);
  },

  async reconnect_retries_a_lost_video() {
    mediaFails = true;
    await open(1);
    assert.equal(page.B.message.text, "video load failed");
    mediaFails = false;
    stream.emit("error"); // browsers always report the drop before the reopen
    stream.emit("open");
    await answer(states()[1], snap(1));
    assert.ok(page.B.video && !page.B.message);
  },

  async hung_render_is_overtaken_by_the_newest() {
    await open(1, { ready: false });
    for (let rev = 2; rev < 4; rev++) {
      announce(rev);
      await answer(states().at(-1), snap(rev, { ready: false }));
    }
    assert.equal(renders().length, 1);
    await wait();
    assert.deepEqual(renders().map((r) => r.query.fp), ["f1", "f3"]);
    await answer(renders()[1], rendered(3));
    assert.equal(page.B.S.rev, 3);
    assert.ok(page.B.video && !page.B.message);
  },

  async slow_render_with_nothing_newer_is_not_cancelled() {
    await open(1, { ready: false });
    await wait();
    assert.ok(!renders()[0].aborted);
    await answer(renders()[0], rendered(1));
    assert.equal(renders().length, 1);
    assert.deepEqual(media, [url(1)]);
  },

  async reconnect_sends_the_snapshot_behind_a_hung_render() {
    await open(1, { ready: false });
    announce(2);
    await answer(states()[1], snap(2, { ready: false }));
    stream.emit("error");
    stream.emit("open");
    announce(2);
    await settle();
    assert.deepEqual(renders().map((r) => r.query.fp), ["f1", "f2"]);
    await answer(renders()[1], rendered(2));
    assert.equal(page.B.S.rev, 2);
  },

  async render_that_survives_a_reconnect_is_still_shown() {
    await open(1, { ready: false });
    stream.emit("error");
    stream.emit("open");
    announce(1);
    await answer(renders()[0], rendered(1));
    assert.equal(renders().length, 1);
    assert.ok(page.B.video && !page.B.message);
  },

  async hung_state_does_not_swallow_revisions() {
    await open(1);
    announce(2);
    announce(3);
    await wait();
    assert.ok(states()[1].aborted);
    assert.equal(states().length, 3);
    await answer(states()[2], snap(3));
    assert.equal(page.B.S.rev, 3);
  },

  async reconnect_replaces_a_hung_state() {
    await open(1);
    announce(2);
    stream.emit("error");
    stream.emit("open");
    announce(2);
    assert.equal(states().length, 3);
    await answer(states()[2], snap(2));
    assert.equal(page.B.S.rev, 2);
    assert.equal(states().length, 3);
  },

  async stalled_older_video_does_not_delay_the_newer_state() {
    await open(1);
    stalled = url(2);
    announce(2);
    announce(3);
    await answer(states()[1], snap(2));
    assert.equal(states().length, 3);
    await answer(states()[2], snap(3));
    assert.equal(page.B.S.rev, 3);
    assert.deepEqual(media, [url(1), url(2), url(3)]);
  },

  async retry_after_a_target_switch_loads_the_new_target() {
    await open(1);
    page.retarget(page.B, { alt: "alt", rev: null });
    page.B.video.emit("error"); // the old picture dies while the new target loads
    page.B.cover.children.at(-1).onclick({ stopPropagation() {} }); // Retry
    await settle();
    assert.equal(renders().length, 0);
    await answer(states().at(-1), snap(1, { alt: "alt" }));
    assert.equal(page.B.S.alt, "alt");
    assert.deepEqual(media, [url(1), url(1, "k1", "alt")]);
  },

  async render_lost_after_the_reconnect_is_retried() {
    await open(1, { ready: false });
    stream.emit("error");
    stream.emit("open");
    announce(1);
    await drop(renders()[0]);
    await answer(states()[1], snap(1, { ready: false }));
    await answer(renders()[1], rendered(1));
    assert.ok(page.B.video && !page.B.message);
  },

  async failure_after_a_reconnect_is_retried_once() {
    await open(1, { ready: false });
    stream.emit("error");
    stream.emit("open");
    await drop(renders()[0]);
    await answer(states()[1], snap(1, { ready: false }));
    await answer(renders()[1], { ok: false, error: "ffmpeg failed" }, false);
    assert.equal(page.B.message.text, "ffmpeg failed");
    assert.equal(states().length, 2);
  },

  async reconnect_leaves_a_working_pane_alone() {
    await open(1);
    stream.emit("error");
    stream.emit("open");
    announce(1);
    await settle();
    assert.equal(states().length, 1);
  },
};

scenarios[process.argv[3]]().then(() => console.log("ok"), (err) => { console.error(err); process.exit(1); });
