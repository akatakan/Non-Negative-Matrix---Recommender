import { useEffect, useMemo, useState } from "react";

const AGES = { 1: "18 altı", 18: "18–24", 25: "25–34", 35: "35–44", 45: "45–49", 50: "50–55", 56: "56+" };
const GENRES_TR = {
  Action: "Aksiyon", Adventure: "Macera", Animation: "Animasyon", "Children's": "Çocuk",
  Comedy: "Komedi", Crime: "Suç", Documentary: "Belgesel", Drama: "Dram", Fantasy: "Fantastik",
  "Film-Noir": "Kara film", Horror: "Korku", Musical: "Müzikal", Mystery: "Gizem",
  Romance: "Romantik", "Sci-Fi": "Bilim kurgu", Thriller: "Gerilim", War: "Savaş", Western: "Western",
};
const HUES = {
  Action: 12, Adventure: 32, Animation: 280, "Children's": 320, Comedy: 48, Crime: 350,
  Documentary: 190, Drama: 220, Fantasy: 265, "Film-Noir": 230, Horror: 0, Musical: 300,
  Mystery: 245, Romance: 335, "Sci-Fi": 175, Thriller: 205, War: 90, Western: 25,
};
const PAGE = 8;

// "Bicycle Thief, The (Ladri di biciclette) (1948)" -> ["The Bicycle Thief (Ladri di biciclette)", "1948"]
function splitTitle(name) {
  const match = name.match(/^(.*?)(?: \((\d{4})\))?$/);
  const title = match[1].replace(/^(.*?), (The|A|An|La|Le|Les|Il|El|Das|Die|Der)( \(.*\))?$/, "$2 $1$3");
  return [title, match[2] ?? ""];
}
const genresOf = (genre) => genre.split("|");
const tr = (g) => GENRES_TR[g] ?? g;

async function api(path, body, signal) {
  const response = await fetch(`/api/${path}`, body
    ? { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" }, signal }
    : { signal });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? response.statusText);
  return data;
}

function useDebounced(value, delay) {
  const [current, setCurrent] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setCurrent(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return current;
}

function useStored(key, initial) {
  const [value, setValue] = useState(() => {
    try { return JSON.parse(localStorage.getItem(key)) ?? initial; } catch { return initial; }
  });
  useEffect(() => { localStorage.setItem(key, JSON.stringify(value)); }, [key, value]);
  return [value, setValue];
}

// Genres a viewer liked: the ones they picked plus the top genres of films rated 4 or 5.
function likedGenres(picked, rated) {
  const counts = {};
  rated.filter(([, , rating]) => rating >= 4)
    .forEach(([, genre]) => genresOf(genre).forEach((g) => { counts[g] = (counts[g] ?? 0) + 1; }));
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([g]) => g);
  return new Set([...picked, ...top]);
}

function reasonFor(movie, liked, weight) {
  if (movie.cf != null && weight >= 0.3 && movie.cf >= 4) return "Benzer zevkteki izleyiciler çok beğendi";
  const matched = genresOf(movie.genre).filter((g) => liked.has(g));
  if (matched.length) return `Sevdiğin türlerden: ${matched.map(tr).join(", ")}`;
  return "Genel olarak çok beğenilen bir film";
}

function balanceText(weight, mine) {
  if (weight === 0) return mine
    ? "Henüz film puanlamadın. Öneriler seçtiğin türlere ve genel beğeniye göre."
    : "Öneriler türlere ve genel beğeniye göre.";
  if (weight < 0.5) return "Öneriler çoğunlukla tür uyumuna dayanıyor. Birkaç film daha puanla, benzer izleyicilerin zevki devreye girsin.";
  return "Öneriler büyük ölçüde benzer zevkteki izleyicilere dayanıyor.";
}

function Stars({ value = 0, onChange, label, size = "md" }) {
  const [hover, setHover] = useState(0);
  const shown = hover || value;
  return (
    <div className={`stars ${size}`} role="radiogroup" aria-label={label} onMouseLeave={() => setHover(0)}>
      {[1, 2, 3, 4, 5].map((star) => (
        <button key={star} type="button" role="radio" aria-checked={value === star}
          aria-label={`${star} yıldız`} className={star <= shown ? "on" : ""}
          onMouseEnter={() => setHover(star)} onClick={() => onChange(star)}>★</button>
      ))}
    </div>
  );
}

function Poster({ genre, title, small }) {
  const [first, second = first] = genresOf(genre);
  return (
    <div className={`poster ${small ? "small" : ""}`} style={{ "--h1": HUES[first] ?? 220, "--h2": HUES[second] ?? 220 }} aria-hidden="true">
      <span>{title.replace(/^(The|A|An) /, "").slice(0, 1)}</span>
    </div>
  );
}

function ScoreBar({ label, value, tone }) {
  return (
    <div className="score">
      <span>{label}</span>
      <div className="track"><div className={`fill ${tone}`} style={{ width: value == null ? 0 : `${(value - 1) * 25}%` }} /></div>
      <b>{value == null ? "—" : value.toFixed(1)}</b>
    </div>
  );
}

function MovieCard({ movie, index, reason, onRate }) {
  const [title, year] = splitTitle(movie.moviename);
  return (
    <article className="card" style={{ animationDelay: `${index * 40}ms` }}>
      <Poster genre={movie.genre} title={title} />
      <div className="card-body">
        <div className="card-top">
          <span className="rank">{index + 1}. öneri</span>
          <span className="predicted" title="Bu filme vermen tahmin edilen puan">★ {movie.hybrid.toFixed(1)}</span>
        </div>
        <h3>{title}</h3>
        <p className="meta">{year && <span>{year}</span>}{genresOf(movie.genre).map((g) => <span key={g} className="tag">{tr(g)}</span>)}</p>
        <p className="reason">{reason}</p>
        <details className="why">
          <summary>Puan nasıl hesaplandı?</summary>
          <ScoreBar label="Tür uyumu" value={movie.cb} tone="cb" />
          <ScoreBar label="Benzer izleyiciler" value={movie.cf} tone="cf" />
        </details>
        {onRate && (
          <div className="seen">
            <span>İzledin mi?</span>
            <Stars size="sm" label={`${title} puanı`} onChange={(r) => onRate(movie.id, r)} />
          </div>
        )}
      </div>
    </article>
  );
}

function Search({ movies, exclude, onPick }) {
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const matches = useMemo(() => {
    const q = query.trim().toLocaleLowerCase("tr");
    if (q.length < 2) return [];
    return movies.filter(([id, name]) => !exclude.has(id) && name.toLocaleLowerCase("tr").includes(q)).slice(0, 8);
  }, [query, movies, exclude]);

  const pick = (id) => { onPick(id); setQuery(""); setActive(0); };
  const onKeyDown = (e) => {
    const count = Math.max(1, matches.length);
    if (e.key === "ArrowDown") { e.preventDefault(); setActive((active + 1) % count); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((active - 1 + count) % count); }
    else if (e.key === "Enter" && matches[active]) pick(matches[active][0]);
    else if (e.key === "Escape") setQuery("");
  };

  return (
    <div className="search">
      <input value={query} onChange={(e) => { setQuery(e.target.value); setActive(0); }} onKeyDown={onKeyDown}
        placeholder="Aklına gelen bir filmi ara, ör. Matrix" aria-label="Film ara"
        role="combobox" aria-expanded={matches.length > 0} aria-controls="search-results" />
      {query.trim().length >= 2 && (
        <ul className="suggestions" id="search-results" role="listbox">
          {matches.length === 0 && <li className="empty">Eşleşen film yok. Filmler İngilizce adlarıyla kayıtlı.</li>}
          {matches.map(([id, name, genre], i) => (
            <li key={id} role="option" aria-selected={i === active}>
              <button type="button" className={i === active ? "active" : ""} onMouseEnter={() => setActive(i)} onClick={() => pick(id)}>
                <span>{splitTitle(name).join(" · ")}</span>
                <small>{genresOf(genre).map(tr).join(", ")}</small>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function RateTile({ movie, value, onRate }) {
  const [id, name, genre] = movie;
  const [title, year] = splitTitle(name);
  return (
    <div className={`tile ${value ? "rated" : ""}`}>
      <Poster genre={genre} title={title} small />
      <div className="tile-body">
        <b title={title}>{title}</b>
        <small>{year} · {genresOf(genre).slice(0, 2).map(tr).join(", ")}</small>
        <Stars size="sm" value={value} label={`${title} puanı`} onChange={(r) => onRate(id, r)} />
      </div>
    </div>
  );
}

function Onboarding({ meta, byId, genres, setGenres, feedback, setFeedback }) {
  const [offset, setOffset] = useState(0);
  const rated = Object.keys(feedback).map(Number).filter((id) => byId.has(id));
  const popular = useMemo(() => meta.movies
    .filter(([, , genre]) => !genres.length || genresOf(genre).some((g) => genres.includes(g)))
    .sort((a, b) => (b[3] ?? 0) - (a[3] ?? 0)), [meta, genres]);
  const page = popular.slice(offset, offset + PAGE);
  const rate = (id, r) => setFeedback({ ...feedback, [id]: r });
  const toggle = (g) => { setGenres(genres.includes(g) ? genres.filter((x) => x !== g) : [...genres, g]); setOffset(0); };

  return (
    <section className="onboarding">
      <div className="step">
        <span className={`dot ${genres.length ? "done" : ""}`}>{genres.length ? "✓" : "1"}</span>
        <div className="step-body">
          <h2>Hangi türleri seversin?</h2>
          <p className="lead">İstediğin kadar seç. Seçmesen de olur.</p>
          <div className="chips">
            {meta.genres.map((g) => (
              <button key={g} type="button" aria-pressed={genres.includes(g)} onClick={() => toggle(g)}
                style={{ "--h": HUES[g] ?? 220 }}>{genres.includes(g) && "✓ "}{tr(g)}</button>
            ))}
          </div>
        </div>
      </div>

      <div className="step">
        <span className={`dot ${rated.length ? "done" : ""}`}>{rated.length ? "✓" : "2"}</span>
        <div className="step-body">
          <h2>İzlediğin filmleri puanla</h2>
          <p className="lead">Ne kadar çok puanlarsan öneriler o kadar sana özel olur. 5 film iyi bir başlangıç.</p>
          <Search movies={meta.movies} exclude={new Set(rated)} onPick={(id) => rate(id, 4)} />
          <div className="tiles-head">
            <span>{genres.length ? "Seçtiğin türlerde popüler filmler" : "En çok izlenen filmler"}</span>
            <button type="button" className="link" onClick={() => setOffset(offset + PAGE >= popular.length ? 0 : offset + PAGE)}>Başka filmler göster ↻</button>
          </div>
          <div className="tiles">
            {page.map((m) => <RateTile key={m[0]} movie={m} value={feedback[m[0]]} onRate={rate} />)}
          </div>
          {rated.length > 0 && (
            <div className="rated-box">
              <div className="tiles-head">
                <span>Puanladıkların ({rated.length})</span>
                <button type="button" className="link danger" onClick={() => setFeedback({})}>Hepsini temizle</button>
              </div>
              <ul className="rated">
                {rated.map((id) => {
                  const [title] = splitTitle(byId.get(id)[1]);
                  return (
                    <li key={id}>
                      <span className="rated-title" title={title}>{title}</span>
                      <Stars size="sm" value={feedback[id]} label={`${title} puanı`} onChange={(r) => rate(id, r)} />
                      <button type="button" className="remove" aria-label={`${title} kaldır`}
                        onClick={() => { const next = { ...feedback }; delete next[id]; setFeedback(next); }}>×</button>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

function SamplePicker({ users, userId, setUserId, profile }) {
  const index = users.indexOf(userId);
  const [draft, setDraft] = useState(String(userId));
  useEffect(() => setDraft(String(userId)), [userId]);
  const commit = () => { const id = Number(draft); users.includes(id) ? setUserId(id) : setDraft(String(userId)); };

  return (
    <div className="sample">
      <p className="hint">Veri setindeki gerçek bir izleyiciyi seç, sistemin ona ne önerdiğini gör.</p>
      <div className="sample-card">
        <div className="avatar" aria-hidden="true">{profile ? (profile.gender === "M" ? "♂" : "♀") : "…"}</div>
        <div>
          <label className="sample-id">İzleyici #
            <input type="number" value={draft} min={users[0]} max={users.at(-1)} aria-label="İzleyici numarası"
              onChange={(e) => setDraft(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === "Enter" && commit()} />
          </label>
          <small>{profile ? `${profile.gender === "M" ? "Erkek" : "Kadın"} · ${AGES[profile.age] ?? "—"} yaş · ${profile.history.length} film puanladı` : "Yükleniyor…"}</small>
        </div>
      </div>
      <div className="sample-nav">
        <button type="button" disabled={index <= 0} onClick={() => setUserId(users[index - 1])}>‹ Önceki</button>
        <button type="button" onClick={() => setUserId(users[Math.floor(Math.random() * users.length)])}>Rastgele</button>
        <button type="button" disabled={index >= users.length - 1} onClick={() => setUserId(users[index + 1])}>Sonraki ›</button>
      </div>
    </div>
  );
}

export default function App() {
  const [meta, setMeta] = useState(null);
  const [rank, setRank] = useState(55);
  const [n, setN] = useStored("nmf-n", 10);
  const [k, setK] = useState(10);
  const [mode, setMode] = useStored("nmf-mode", "me");
  const [userId, setUserId] = useStored("nmf-user", 67);
  const [genres, setGenres] = useStored("nmf-genres", []);
  const [feedback, setFeedback] = useStored("nmf-feedback", {});
  const [profile, setProfile] = useState(null);
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState({ loading: true, error: null });
  const [trainedRanks] = useState(() => new Set());

  useEffect(() => { api("meta").then(setMeta).catch((e) => setStatus({ loading: false, error: e.message })); }, []);

  const mine = mode === "me";
  const request = useDebounced(useMemo(() => (mine
    ? { rank, n, k, user: null, genres, feedback }
    : { rank, n, k, user: userId }), [mine, rank, n, k, userId, genres, feedback]), 300);

  useEffect(() => {
    if (mine) return;
    setProfile(null);
    const controller = new AbortController();
    api(`users/${userId}`, null, controller.signal).then(setProfile).catch(() => {});
    return () => controller.abort();
  }, [mine, userId]);

  useEffect(() => {
    if (!meta) return;
    const controller = new AbortController();
    setStatus({ loading: true, error: null, training: !trainedRanks.has(request.rank) });
    api("recommend", request, controller.signal)
      .then((data) => { trainedRanks.add(request.rank); setResult(data); setStatus({ loading: false, error: null }); })
      .catch((e) => e.name !== "AbortError" && setStatus({ loading: false, error: e.message }));
    return () => controller.abort();
  }, [meta, request, trainedRanks]);

  const byId = useMemo(() => new Map((meta?.movies ?? []).map((m) => [m[0], m])), [meta]);
  const liked = useMemo(() => (mine
    ? likedGenres(genres, Object.entries(feedback).map(([id, r]) => [id, byId.get(Number(id))?.[2] ?? "", r]))
    : likedGenres([], (profile?.history ?? []).map((m) => [m.id, m.genre, m.rating]))), [mine, genres, feedback, byId, profile]);
  const weight = result?.weight ?? 0;

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <span className="logo">▶</span>
          <div><h1>Sinema Pusulası</h1><p>Zevkine göre film önerileri</p></div>
        </div>

        <div className="segmented" role="tablist" aria-label="Kimin için öneri">
          <button role="tab" aria-selected={mine} onClick={() => setMode("me")}>Benim için</button>
          <button role="tab" aria-selected={!mine} onClick={() => setMode("sample")}>Örnek izleyici</button>
        </div>

        {!mine && meta && <SamplePicker users={meta.users} userId={userId} setUserId={setUserId} profile={profile} />}

        <div className="field">
          <span>Kaç öneri görmek istersin?</span>
          <div className="segmented small">
            {[5, 10, 20].map((v) => <button key={v} type="button" aria-pressed={n === v} onClick={() => setN(v)}>{v}</button>)}
          </div>
        </div>

        <div className="weight">
          <div className="weight-head">Öneriler neye dayanıyor?</div>
          <div className="weight-bar" role="img" aria-label={`Yüzde ${Math.round(weight * 100)} benzer izleyiciler`}><div style={{ width: `${weight * 100}%` }} /></div>
          <div className="weight-legend"><span className="cb">● Tür uyumu</span><span className="cf">● Benzer izleyiciler</span></div>
          <p>{balanceText(weight, mine)}</p>
        </div>

        <details className="settings">
          <summary>Gelişmiş ayarlar</summary>
          <label className="range">
            <span className="range-head"><span>Model ayrıntısı</span><b>{rank}</b></span>
            <input type="range" min={5} max={120} step={5} value={rank} onChange={(e) => setRank(Number(e.target.value))} />
            <small>NMF'nin kaç gizli zevk boyutu öğreneceği. Her yeni değerde model ~15 sn eğitilir.</small>
          </label>
          <label className="range">
            <span className="range-head"><span>Kişiselleşme hızı</span><b>{k}</b></span>
            <input type="range" min={1} max={50} value={k} onChange={(e) => setK(Number(e.target.value))} />
            <small>Bu kadar film puanlandığında benzer izleyiciler ile tür uyumu eşit ağırlık alır. Küçük değer, daha hızlı kişiselleşme demek.</small>
          </label>
        </details>
      </aside>

      <main className="content">
        {mine && meta && <Onboarding meta={meta} byId={byId} genres={genres} setGenres={setGenres} feedback={feedback} setFeedback={setFeedback} />}

        <header className="results-head">
          <div>
            <h2>{mine ? "Senin için öneriler" : `İzleyici #${userId} için öneriler`}</h2>
            <p className="lead">{mine ? "Bir öneriyi puanlarsan listeden çıkar ve öneriler hemen güncellenir." : "Bu izleyicinin daha önce puanlamadığı filmler."}</p>
          </div>
          {status.loading && <span className="pill">{status.training ? "Model hazırlanıyor, ilk seferde ~15 sn…" : "Güncelleniyor…"}</span>}
        </header>

        {status.error && <div className="alert" role="alert">Öneriler alınamadı: {status.error}. Sunucu çalışıyor mu? (<code>python api.py</code>)</div>}

        {result
          ? <div className={`grid ${status.loading ? "stale" : ""}`}>
              {result.rows.map((m, i) => (
                <MovieCard key={m.id} movie={m} index={i} reason={reasonFor(m, liked, weight)}
                  onRate={mine ? (id, r) => setFeedback({ ...feedback, [id]: r }) : null} />
              ))}
            </div>
          : !status.error && <div className="grid">{Array.from({ length: n }, (_, i) => <div key={i} className="card skeleton" />)}</div>}

        {!mine && profile && (
          <details className="history">
            <summary>Bu izleyicinin puanladığı filmler ({profile.history.length})</summary>
            <table>
              <thead><tr><th>Film</th><th>Yıl</th><th>Tür</th><th>Puan</th></tr></thead>
              <tbody>
                {profile.history.map((m) => {
                  const [title, year] = splitTitle(m.moviename);
                  return (
                    <tr key={m.id}>
                      <td>{title}</td><td>{year}</td>
                      <td>{genresOf(m.genre).map(tr).join(", ")}</td>
                      <td className="stars-cell" aria-label={`${m.rating} yıldız`}>{"★".repeat(m.rating)}<span>{"★".repeat(5 - m.rating)}</span></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </details>
        )}
      </main>
    </div>
  );
}
