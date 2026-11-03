import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import Analyze from "./pages/Analyze.jsx";
import RowCheck from "./pages/RowCheck.jsx";
import Results from "./pages/Results.jsx";
import History from "./pages/History.jsx";
import ModelPage from "./pages/ModelPage.jsx";
import Attacks from "./pages/Attacks.jsx";

const Logo = () => (
  <svg viewBox="0 0 32 32" aria-hidden="true">
    <rect width="32" height="32" rx="7" fill="var(--ink)" />
    <path d="M5 19h5l3-9 4 14 3-8h7" fill="none" stroke="var(--paper)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

const PAGES = [["analyze", "Analyze traffic"], ["row", "Inspect one flow"], ["attacks", "Attack families"], ["results", "Results"], ["models", "Models"], ["history", "History"]];

export default function App() {
  const [page, setPage] = useState(() => (location.hash.slice(1) in Object.fromEntries(PAGES) ? location.hash.slice(1) : "analyze"));
  const [info, setInfo] = useState(null);
  const [err, setErr] = useState(null);
  const [rowText, setRowText] = useState("");
  const [mode, setMode] = useState("auto");     // which models decide the verdict, shared by Analyze and Inspect

  useEffect(() => { api.models().then(setInfo).catch((e) => setErr(e.message)); }, []);
  useEffect(() => {
    const on = () => { const h = location.hash.slice(1); if (PAGES.some(([k]) => k === h)) setPage(h); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  useEffect(() => { history.replaceState(null, "", "#" + page); window.scrollTo(0, 0); }, [page]);

  // a fresh object each call so inspecting the same row twice still re-runs it
  const inspect = (text) => { setRowText({ text }); setPage("row"); };
  const ctx = { info, setPage, inspect, mode, setMode };
  const failed = info ? Object.entries(info.errors || {}) : [];

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand"><Logo /> IDS-MTran Console</div>
        <nav className="nav" aria-label="Main">
          {PAGES.map(([k, l]) => (
            <button key={k} aria-current={page === k ? "page" : undefined} onClick={() => setPage(k)}>{l}</button>
          ))}
        </nav>
        <div className="spacer" />
        <div className="ctrl">
          {info && <span>{info.models.length} models loaded · {info.device.toUpperCase()} · {info.precision}</span>}
          <a href="/report" target="_blank" rel="noreferrer">Full report ↗</a>
        </div>
      </header>

      {err && <div className="banner err">Cannot reach the API: {err}. Start the backend (run_windows.bat) and reload.</div>}
      {failed.length > 0 && <div className="banner err">Not loaded: {failed.map(([k, v]) => `${k} (${v})`).join("; ")}</div>}

      {page === "analyze" && <Analyze {...ctx} />}
      {page === "row" && <RowCheck {...ctx} initial={rowText} />}
      {page === "attacks" && <Attacks {...ctx} />}
      {page === "results" && <Results {...ctx} />}
      {page === "models" && <ModelPage {...ctx} />}
      {page === "history" && <History {...ctx} />}
      <footer className="foot">IDS-MTran · Task 1 binary detection + Task 2 attack-family classification · Gate 2D models trained 22–25 Oct 2026. Predictions are research outputs, not a production IDS.</footer>
    </div>
  );
}
