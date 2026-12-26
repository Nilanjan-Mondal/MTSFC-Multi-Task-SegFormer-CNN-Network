import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ScanLine,
  LayoutDashboard,
  ImagePlus,
  Database,
  ChartNoAxesCombined,
  Settings2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ArrowUpRight,
  UploadCloud,
  ShieldCheck,
  Radar,
  Cpu,
  Layers3,
  Grid2X2,
  Download,
  Play,
  X,
  Search,
  RefreshCw,
  CircleHelp,
  SlidersHorizontal,
  Maximize2,
  FileImage,
  Camera,
  Menu,
  Info,
  CheckCircle2,
  MapPin,
  Activity,
  PanelLeftClose,
  LoaderCircle,
  FileDown,
} from "lucide-react";
import Plot from "./Plot";
import {
  Overview,
  PaperPerformance,
  DatasetPreview,
  Architecture,
} from "./Research";
import {
  decodeBytes,
  decodeFloats,
  csvRows,
  raster,
  overlay,
  npy,
  download,
  canvasBlob,
  number,
  percent,
} from "./analysis";
import JSZip from "jszip";
import "./style.css";
const nav = [
  ["overview", "Research overview", LayoutDashboard],
  ["analysis", "Live inspection", ScanLine],
  ["metrics", "Model performance", ChartNoAxesCombined],
  ["settings", "Project settings", Settings2],
];
async function api(url, options) {
  const r = await fetch("/api" + url, options);
  let d;
  try {
    d = await r.json();
  } catch {
    throw new Error(
      "Unexpected response from the local backend. Check that it is running.",
    );
  }
  if (!r.ok)
    throw new Error(
      typeof d.detail === "string" ? d.detail : JSON.stringify(d.detail || d),
    );
  return d;
}
function format(n) {
  return Number.isFinite(n) ? n.toLocaleString() : "—";
}
function Panel({ title, desc, actions, children, className = "" }) {
  return (
    <section className={"panel " + className}>
      <div className="panel-head">
        <div>
          <h2>{title}</h2>
          {desc && <p>{desc}</p>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  );
}
function Stat({ label, value, unit, detail }) {
  return (
    <div className="stat">
      <span>{label}</span>
      <div className="stat-value">
        {value}
        {unit && <small>{unit}</small>}
      </div>
      {detail && <p>{detail}</p>}
    </div>
  );
}
function Empty({ icon: Icon = ScanLine, title, children }) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Icon size={30} />
      </div>
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}
const scaleStyle = {
  depth: {
    background:
      "linear-gradient(90deg,#000004,#3b0f70,#8c2981,#de4968,#fe9f6d,#fcfdbf)",
  },
  probability: {
    background:
      "linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)",
  },
  error: {
    background:
      "linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)",
  },
};
function MapTile({
  name,
  note,
  src,
  values,
  mask,
  n,
  kind = "depth",
  lo = 1,
  hi = 120,
  onExpand,
}) {
  const canvas = useRef(null);
  const [hover, setHover] = useState(null);
  useEffect(() => {
    if (values && canvas.current) {
      const c = raster(n, values, mask, kind, lo, hi);
      canvas.current.width = canvas.current.height = n;
      canvas.current.getContext("2d").drawImage(c, 0, 0);
    }
  }, [values, mask, n, kind, lo, hi]);
  const save = () => {
    if (canvas.current)
      canvasBlob(canvas.current).then((b) =>
        download(b, name.toLowerCase().replaceAll(" ", "_") + ".png"),
      );
    else if (src) {
      const a = document.createElement("a");
      a.href = src;
      a.download = name.toLowerCase().replaceAll(" ", "_") + ".png";
      a.click();
    }
  };
  return (
    <article className="map-tile">
      <div className="tile-head">
        <strong>{name}</strong>
        <div>
          <button
            className="icon-btn"
            title="Download PNG"
            aria-label={"Download " + name}
            onClick={save}
          >
            <Download size={15} />
          </button>
          {onExpand && (
            <button
              className="icon-btn"
              title="Expand image"
              aria-label={"Expand " + name}
              onClick={() =>
                onExpand({
                  name,
                  src: canvas.current ? canvas.current.toDataURL() : src,
                })
              }
            >
              <Maximize2 size={15} />
            </button>
          )}
        </div>
      </div>
      <div className="map-frame">
        {values ? (
          <canvas
            ref={canvas}
            className="map-image"
            onMouseMove={(e) => {
              const b = e.currentTarget.getBoundingClientRect();
              let x = Math.min(
                  n - 1,
                  Math.max(0, Math.floor(((e.clientX - b.left) * n) / b.width)),
                ),
                y = Math.min(
                  n - 1,
                  Math.max(0, Math.floor(((e.clientY - b.top) * n) / b.height)),
                ),
                i = y * n + x;
              setHover({
                x,
                y,
                value:
                  (!mask || mask[i]) && Number.isFinite(values[i])
                    ? values[i]
                    : null,
              });
            }}
            onMouseLeave={() => setHover(null)}
          />
        ) : (
          <img className="map-image" src={src} alt={name} />
        )}
        {hover && (
          <div className="pixel-tip">
            x {hover.x} · y {hover.y} ·{" "}
            {hover.value === null
              ? "Excluded"
              : kind === "mask"
                ? hover.value
                  ? "Pothole"
                  : "Background"
                : number(hover.value, 2) +
                  (kind === "error"
                    ? "%"
                    : kind === "probability"
                      ? ""
                      : " cm")}
          </div>
        )}
      </div>
      {values && kind !== "mask" && (
        <div className="scale">
          <span>
            {number(lo, 0)}
            {kind === "error" ? "%" : kind === "depth" ? " cm" : ""}
          </span>
          <i style={scaleStyle[kind]} />
          <span>
            {number(hi, 0)}
            {kind === "error" ? "%" : kind === "depth" ? " cm" : ""}
          </span>
        </div>
      )}
      <p>{note}</p>
    </article>
  );
}
function App() {
  const [page, setPage] = useState("overview"),
    [health, setHealth] = useState(null),
    [path, setPath] = useState(""),
    [settingsError, setSettingsError] = useState(""),
    [configuring, setConfiguring] = useState(false),
    [menu, setMenu] = useState(false);
  const [file, setFile] = useState(null),
    [preview, setPreview] = useState(""),
    [sample, setSample] = useState(null),
    [opacity, setOpacity] = useState(0.55),
    [gtDepth, setGtDepth] = useState(null),
    [gtLabel, setGtLabel] = useState(null);
  const [result, setResult] = useState(null),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [zoom, setZoom] = useState(null),
    [raw, setRaw] = useState(false),
    [axis, setAxis] = useState("row"),
    [cross, setCross] = useState(null),
    [drag, setDrag] = useState(false),
    [elapsed, setElapsed] = useState(0);
  const [camera, setCamera] = useState(false);
  const video = useRef(null),
    stream = useRef(null),
    fileInput = useRef(null),
    cameraInput = useRef(null),
    resultsRef = useRef(null);
  async function refresh() {
    try {
      const h = await api("/health");
      setHealth(h);
      setPath(h.archive || "");
      setSettingsError(h.error || "");
    } catch (e) {
      setHealth(null);
      setSettingsError(e.message);
    }
  }
  useEffect(() => {
    refresh();
  }, []);
  useEffect(() => {
    function handle(e) {
      if (e.key === "Escape") {
        setZoom(null);
        setCamera(false);
        setMenu(false);
      }
    }
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, []);
  useEffect(() => {
    if (!busy) return;
    setElapsed(0);
    const t = setInterval(() => setElapsed((x) => x + 1), 1000);
    return () => clearInterval(t);
  }, [busy]);
  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }
    const u = URL.createObjectURL(file);
    setPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  useEffect(() => {
    if (camera) {
      navigator.mediaDevices
        ?.getUserMedia({ video: { facingMode: "environment" } })
        .then((s) => {
          if (!video.current) {
            s.getTracks().forEach((t) => t.stop());
            return;
          }
          stream.current = s;
          video.current.srcObject = s;
          video.current.play().catch(() => {});
        })
        .catch((e) => {
          setCamera(false);
          setError("Camera unavailable: " + e.message);
        });
    }
    return () => {
      stream.current?.getTracks().forEach((t) => t.stop());
      stream.current = null;
    };
  }, [camera]);
  function choose(f) {
    if (busy || !f) return;
    if (
      !/^image\//.test(f.type) &&
      !/\.(png|jpe?g|webp|bmp|tiff?)$/i.test(f.name)
    ) {
      setError("Select a supported road image.");
      return;
    }
    if (f.size > 30 * 1024 * 1024) {
      setError("Maximum file size is 30 MB.");
      return;
    }
    setFile(f);
    setSample(null);
    setResult(null);
    setError("");
    setGtDepth(null);
    setGtLabel(null);
  }
  function selectSample(s) {
    setSample(s);
    setFile(null);
    setResult(null);
    setError("");
    setGtDepth(null);
    setGtLabel(null);
    setPage("analysis");
    setMenu(false);
    window.scrollTo({ top: 0, behavior: "instant" });
  }
  async function attach(e) {
    e.preventDefault();
    setConfiguring(true);
    setSettingsError("");
    try {
      await api("/project", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      await refresh();
      setResult(null);
      setSample(null);
      setPage("analysis");
      window.scrollTo({ top: 0, behavior: "instant" });
    } catch (e) {
      setSettingsError(e.message);
    } finally {
      setConfiguring(false);
    }
  }
  async function run() {
    if ((gtDepth && !gtLabel) || (!gtDepth && gtLabel)) {
      setError(
        "Provide both the ground-truth depth array and annotation, or remove both.",
      );
      return;
    }
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const fd = new FormData();
      fd.set("mode", "combined");
      if (sample) fd.set("sample", sample.key);
      else if (file) fd.set("file", file);
      if (gtDepth) fd.set("gt_depth", gtDepth);
      if (gtLabel) fd.set("gt_label", gtLabel);
      const data = await api("/predict", { method: "POST", body: fd });
      setResult(data);
      setCross(null);
      setTimeout(
        () =>
          resultsRef.current?.scrollIntoView({
            behavior: "smooth",
            block: "start",
          }),
        100,
      );
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  const project = health?.project;
  const img = sample
    ? "/api/dataset/" + encodeURIComponent(sample.key) + "/image"
    : preview;
  const decoded = useMemo(() => {
    if (!result) return null;
    const gt = result.ground_truth;
    return {
      n: result.size,
      p: decodeFloats(result.probability),
      m: decodeBytes(result.mask),
      d: decodeFloats(result.depth),
      md: decodeFloats(result.masked_depth),
      display: decodeBytes(result.display_region),
      gt: gt
        ? {
            mask: decodeBytes(gt.mask),
            depth: decodeFloats(gt.depth),
            valid: decodeBytes(gt.valid),
            region: decodeBytes(gt.region),
            ape: decodeFloats(gt.absolute_percentage_error),
          }
        : null,
    };
  }, [result]);
  const mask = decoded?.m ?? null;
  const depthMask = decoded?.display ?? null;
  const stats = result?.prediction_summary ?? null;
  const cmp = result?.evaluation ?? null;
  const [overlaySrc, setOverlaySrc] = useState("");
  useEffect(() => {
    let gone = false;
    if (mask && result)
      overlay(decoded.n, result.image, mask, opacity)
        .then((c) => {
          if (!gone) setOverlaySrc(c.toDataURL("image/png"));
        })
        .catch(() => {
          if (!gone) setOverlaySrc("");
        });
    return () => {
      gone = true;
    };
  }, [decoded, mask, result, opacity]);
  const [exportBusy, setExportBusy] = useState(false);
  const lo = 1,
    hi = 120;
  const go = (p) => {
    if (busy) return;
    setPage(p);
    setMenu(false);
    window.scrollTo({ top: 0, behavior: "instant" });
  };
  async function exportAll() {
    if (!result) return;
    setExportBusy(true);
    try {
      const z = new JSZip(),
        n = decoded.n;
      z.file("raw_depth_cm.npy", npy(decoded.d, n));
      z.file("masked_depth_cm.npy", npy(decoded.md, n));
      z.file("probability.npy", npy(decoded.p, n));
      z.file("mask.png", await canvasBlob(raster(n, mask, null, "mask")));
      z.file(
        "masked_depth.png",
        await canvasBlob(raster(n, decoded.md, null, "depth", lo, hi)),
      );
      z.file(
        "probability.png",
        await canvasBlob(raster(n, decoded.p, null, "probability", 0, 1)),
      );
      z.file(
        "overlay.png",
        await canvasBlob(await overlay(n, result.image, mask, opacity)),
      );
      z.file("input.png", result.image.split(",")[1], { base64: true });
      if (cmp && decoded.gt) {
        z.file("absolute_percentage_error.npy", npy(decoded.gt.ape, n));
        z.file(
          "absolute_percentage_error.png",
          await canvasBlob(raster(n, decoded.gt.ape, null, "error", 0, 100)),
        );
        z.file("per_sample_metrics.csv", csvRows([cmp.metrics]));
        z.file("depth_comparison.csv", csvRows([cmp.comparison]));
      }
      z.file(
        "summary.json",
        JSON.stringify(
          {
            filename: result.filename,
            source: result.source,
            segmentation_rule: "argmax",
            prediction_summary: stats,
            checkpoints: result.checkpoints,
            epochs: result.epochs,
            parameters: result.parameters,
            evaluation: cmp,
          },
          null,
          2,
        ),
      );
      z.file(
        "README.txt",
        "All scientific outputs are returned by the original Python evaluator. Masked depth is in cm; it is not road depression. Excluded pixels are NaN. Evaluation requires real ground truth.",
      );
      download(await z.generateAsync({ type: "blob" }), "mtsfc-analysis.zip");
    } catch (e) {
      setError(e.message);
    } finally {
      setExportBusy(false);
    }
  }
  return (
    <div className="app-shell">
      {menu && (
        <button
          className="mobile-backdrop"
          aria-label="Close navigation"
          onClick={() => setMenu(false)}
        />
      )}
      <aside className={"sidebar " + (menu ? "mobile-open" : "")}>
        <button
          className="brand"
          onClick={() => go("overview")}
          aria-label="MTSFC overview"
        >
          <span className="brand-icon">
            <ScanLine size={27} />
          </span>
          <div>
            MTSFC<small>RESEARCH WORKBENCH</small>
          </div>
        </button>
        <div className="nav-label">WORKSPACE</div>
        <nav>
          {nav.map(([id, label, Icon]) => (
            <button
              key={id}
              title={label}
              aria-current={page === id ? "page" : undefined}
              disabled={busy}
              onClick={() => go(id)}
              className={page === id ? "active" : ""}
            >
              <Icon size={19} />
              <span>{label}</span>
              {page === id && <span className="active-indicator" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="engine-card">
            <div className="engine-title">
              <Cpu size={17} /> Inference engine
            </div>
            <div className="engine-state">
              <span
                className={
                  health?.ready && health?.inference_dependencies_present
                    ? "dot online"
                    : "dot off"
                }
              />
              {health?.ready
                ? health.inference_dependencies_present
                  ? "Archive connected"
                  : "Dependencies missing"
                : health
                  ? "Archive not connected"
                  : "Backend unavailable"}
            </div>
            <p>
              SegFormer-B0 + CNN
              <br />
              Local trained checkpoints
            </p>
            <button onClick={() => go("settings")}>
              Manage connection <ArrowUpRight size={13} />
            </button>
          </div>
          <div className="version">
            <span>MTSFC · Research interface</span>
          </div>
        </div>
      </aside>
      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="mobile-menu icon-btn"
              aria-label="Toggle menu"
              aria-expanded={menu}
              onClick={() => setMenu(!menu)}
            >
              <Menu />
            </button>
            <span>Workspace</span>
            <ChevronRight size={14} />
            <b>{nav.find((n) => n[0] === page)?.[1]}</b>
          </div>
          <div className="top-status">
            <span className="local">
              <ShieldCheck size={15} /> Local processing
            </span>
            <span className="status-pill">
              <span className={"dot " + (health?.ready ? "online" : "off")} />
              {health?.ready
                ? "Project connected"
                : health
                  ? "Setup required"
                  : "Backend unavailable"}
            </span>
          </div>
        </header>
        <div className="content">
          {page === "overview" && <Overview go={go} onExpand={setZoom} />}
          {page === "analysis" && (
            <>
              <div className="page-heading">
                <div>
                  <div className="eyebrow">
                    <Radar size={15} /> RGB-ONLY INFERENCE
                  </div>
                  <h1>Live inspection</h1>
                  <p>
                    Generate a pothole segmentation mask and dense depth map
                    from a single road photograph.
                  </p>
                </div>
              </div>
              {!health?.ready && (
                <div className="notice warn">
                  <Info size={19} />
                  <div>
                    <strong>
                      {health
                        ? "Connect your trained project"
                        : "Local backend unavailable"}
                    </strong>
                    <p>
                      {health
                        ? "Select the original project ZIP in settings to enable real predictions."
                        : "Start the original Python backend and connect the research archive to enable live predictions."}
                    </p>
                  </div>
                  <button onClick={() => go("settings")} className="secondary">
                    Connect archive
                  </button>
                </div>
              )}
              {health && !health.inference_dependencies_present && (
                <div className="notice warn">
                  <Info size={19} />
                  <div>
                    <strong>Inference dependencies not available</strong>
                    <p>
                      Missing: {(health.missing_dependencies || []).join(", ")}.
                      Run the setup script in your Python environment.
                    </p>
                  </div>
                </div>
              )}
              <div className="input-grid">
                <Panel
                  title="Road image"
                  desc="Upload a road photograph or capture an image using your camera."
                  className="input-panel"
                >
                  <input
                    hidden
                    ref={fileInput}
                    type="file"
                    accept="image/*"
                    onChange={(e) => {
                      choose(e.target.files[0]);
                      e.target.value = "";
                    }}
                  />
                  <input
                    hidden
                    ref={cameraInput}
                    type="file"
                    accept="image/*"
                    capture="environment"
                    onChange={(e) => {
                      choose(e.target.files[0]);
                      e.target.value = "";
                    }}
                  />
                  {!img ? (
                    <div
                      className={"dropzone " + (drag ? "drag" : "")}
                      onDragOver={(e) => {
                        e.preventDefault();
                        setDrag(true);
                      }}
                      onDragLeave={() => setDrag(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setDrag(false);
                        choose(e.dataTransfer.files[0]);
                      }}
                    >
                      <button
                        className="upload-icon"
                        onClick={() => fileInput.current.click()}
                        aria-label="Choose image"
                      >
                        <UploadCloud size={27} />
                      </button>
                      <h3>Drop a road image here</h3>
                      <p>JPG, PNG, WebP · up to 30 MB</p>
                      <button
                        className="primary"
                        onClick={() => fileInput.current.click()}
                      >
                        <ImagePlus size={17} /> Choose image
                      </button>
                      <div className="input-alt">
                        <button
                          onClick={() =>
                            navigator.mediaDevices?.getUserMedia
                              ? setCamera(true)
                              : cameraInput.current.click()
                          }
                        >
                          <Camera size={14} /> Camera
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="selected-input">
                      <img src={img} alt="Selected road image" />
                      <div className="selected-footer">
                        <div>
                          <strong>{sample ? sample.key : file?.name}</strong>
                          <small>
                            {sample
                              ? "Dataset sample · " + sample.split
                              : "Uploaded image"}
                          </small>
                        </div>
                        <button
                          className="secondary"
                          disabled={busy}
                          onClick={() => fileInput.current.click()}
                        >
                          Replace
                        </button>
                      </div>
                    </div>
                  )}
                  {!sample && file && (
                    <details className="gt-input">
                      <summary>
                        Optional ground truth for evaluation (both files
                        required)
                      </summary>
                      <label>
                        Depth array (.npy, mm)
                        <input
                          type="file"
                          accept=".npy"
                          onChange={(e) =>
                            setGtDepth(e.target.files[0] || null)
                          }
                        />
                      </label>
                      <label>
                        YOLO polygon label (.txt)
                        <input
                          type="file"
                          accept=".txt"
                          onChange={(e) =>
                            setGtLabel(e.target.files[0] || null)
                          }
                        />
                      </label>
                    </details>
                  )}
                </Panel>
                <Panel
                  title="Model configuration"
                  desc="Original research evaluation pipeline."
                  className="config-panel"
                >
                  <div className="model-info">
                    <span className="model-glyph">
                      <Layers3 size={21} />
                    </span>
                    <div>
                      <b>SegFormer-B0 + CNN</b>
                      <p>Combined segmentation and depth inference</p>
                    </div>
                  </div>
                  <div className="configuration-list">
                    <div>
                      <span>Input</span>
                      <b>RGB · 352 × 352</b>
                    </div>
                    <div>
                      <span>Segmentation</span>
                      <b>Softmax / argmax</b>
                    </div>
                    <div>
                      <span>Depth target range</span>
                      <b>1–120 cm</b>
                    </div>
                  </div>
                  <details className="paper-details">
                    <summary>Checkpoint details</summary>
                    <p className="muted">
                      Original combined evaluator loads{" "}
                      <code>best_seg_model.pth</code> and{" "}
                      <code>best_model.pth</code>. No weights are changed.
                    </p>
                  </details>
                  <div className="run-area">
                    <button
                      className="primary run-btn"
                      disabled={
                        !img ||
                        busy ||
                        !health?.ready ||
                        !health?.inference_dependencies_present
                      }
                      onClick={run}
                    >
                      {busy ? (
                        <LoaderCircle className="spin" size={20} />
                      ) : (
                        <Play size={18} fill="currentColor" />
                      )}
                      {busy ? "Running inference…" : "Run analysis"}
                      {!busy && <ArrowUpRight size={17} />}
                    </button>
                    <small>
                      {busy
                        ? "Elapsed " +
                          elapsed +
                          "s · first checkpoint load may take longer."
                        : "No retraining · CPU or CUDA automatically selected"}
                    </small>
                  </div>
                </Panel>
              </div>
              {error && (
                <div className="notice warn">
                  <Info size={18} />
                  <span>{error}</span>
                  <button className="icon-btn" onClick={() => setError("")}>
                    <X size={17} />
                  </button>
                </div>
              )}
              <div ref={resultsRef} className="results-anchor" />
              {result && decoded && stats ? (
                <>
                  <div className="section-heading">
                    <div>
                      <div className="eyebrow">
                        <span className="dot online" /> ANALYSIS COMPLETE
                      </div>
                      <h2>Inspection results</h2>
                      <p>
                        {result.filename} · {result.size} × {result.size} ·{" "}
                        {result.device.toUpperCase()} ·{" "}
                        {number(result.inference_ms, 0)} ms inference ·{" "}
                        {format(result.parameters)} parameters per model
                      </p>
                    </div>
                    <button
                      className="primary"
                      onClick={exportAll}
                      disabled={exportBusy}
                    >
                      {exportBusy ? (
                        <LoaderCircle size={16} className="spin" />
                      ) : (
                        <FileDown size={17} />
                      )}{" "}
                      Export results
                    </button>
                  </div>
                  <div className="stat-grid">
                    <Stat
                      label="Valid predicted depth pixels"
                      value={format(stats.count)}
                    />
                    <Stat
                      label="Mean distance"
                      value={number(stats.mean, 2)}
                      unit="cm"
                      detail="Original predicted region"
                    />
                    <Stat
                      label="Median distance"
                      value={number(stats.median, 2)}
                      unit="cm"
                      detail="Original predicted region"
                    />
                    <Stat
                      label="Segmentation rule"
                      value="Argmax"
                      detail="Fixed original model"
                    />
                  </div>
                  <Panel
                    title="Prediction overview"
                    desc="The original evaluator’s predicted region determines the displayed depth map."
                  >
                    <div className="map-grid">
                      <MapTile
                        name="Model input"
                        src={result.image}
                        note="RGB resampled to the model input grid."
                        onExpand={setZoom}
                      />
                      <MapTile
                        name="Segmentation mask"
                        values={mask}
                        n={decoded.n}
                        kind="mask"
                        note="White = predicted pothole."
                        onExpand={setZoom}
                      />
                      <MapTile
                        name="Pothole probability"
                        values={decoded.p}
                        n={decoded.n}
                        kind="probability"
                        lo={0}
                        hi={1}
                        note="Original SegFormer softmax output."
                        onExpand={setZoom}
                      />
                      <MapTile
                        name="Masked pothole depth"
                        values={decoded.md}
                        n={decoded.n}
                        lo={lo}
                        hi={hi}
                        note="Only predicted pothole pixels."
                        onExpand={setZoom}
                      />
                    </div>
                    <details className="gt-input">
                      <summary>Segmentation overlay (display only)</summary>
                      <MapTile
                        name="Segmentation overlay"
                        src={overlaySrc || result.image}
                        note="Mint = original prediction."
                        onExpand={setZoom}
                      />
                      <div className="panel-foot result-controls">
                        <label className="opacity">
                          Overlay opacity{" "}
                          <input
                            aria-label="Overlay opacity"
                            type="range"
                            min=".1"
                            max=".95"
                            step=".05"
                            value={opacity}
                            onChange={(e) => setOpacity(+e.target.value)}
                          />
                          {Math.round(opacity * 100)}%
                        </label>
                        <button
                          className="text-button"
                          onClick={() => setRaw(!raw)}
                        >
                          {raw ? "Hide" : "Show"} full raw depth map{" "}
                          <ChevronDown size={15} />
                        </button>
                      </div>
                    </details>
                    {raw && (
                      <div className="raw-view">
                        <MapTile
                          name="Full raw depth"
                          values={decoded.d}
                          n={decoded.n}
                          lo={1}
                          hi={120}
                          note="Research-only: the model was not directly supervised on background depth."
                          onExpand={setZoom}
                        />
                        <div>
                          <h3>Raw depth output</h3>
                          <p>
                            The CNN generates values across the image.
                            Background predictions are retained for research,
                            but are not used in masked statistics.
                          </p>
                          <button
                            className="secondary"
                            onClick={() =>
                              download(
                                npy(decoded.d, decoded.n),
                                "raw_depth_cm.npy",
                              )
                            }
                          >
                            <Download size={16} /> Raw depth matrix
                          </button>
                        </div>
                      </div>
                    )}
                  </Panel>
                  <DepthDetail
                    decoded={decoded}
                    mask={depthMask}
                    stats={stats}
                    lo={lo}
                    hi={hi}
                    axis={axis}
                    setAxis={setAxis}
                    cross={cross}
                    setCross={setCross}
                  />
                  {decoded.gt && (
                    <GroundTruth
                      decoded={decoded}
                      cmp={cmp}
                      onExpand={setZoom}
                    />
                  )}
                  <div className="notice subtle">
                    <Info size={19} />
                    <div>
                      <strong>Measurement interpretation</strong>
                      <p>
                        Depth represents the learned distance target in
                        centimetres; it is not calibrated road-surface
                        depression. Physical pothole depth, area and volume
                        require camera calibration and a road reference surface.
                      </p>
                    </div>
                  </div>
                </>
              ) : (
                <Panel
                  title="Analysis workspace"
                  desc="Live results will appear here after inference."
                  className="result-empty"
                >
                  <Empty
                    title={
                      busy
                        ? "Running your trained model"
                        : "Ready for your first inspection"
                    }
                    icon={busy ? LoaderCircle : ScanLine}
                  >
                    {busy
                      ? "The local backend is loading weights and processing the selected image."
                      : "Select a road image and run analysis to generate the mask, masked depth map, original predictions and, when available, ground-truth evaluation."}
                  </Empty>
                </Panel>
              )}
            </>
          )}

          {page === "metrics" && (
            <Metrics project={project} go={go} onExpand={setZoom} />
          )}
          {page === "settings" && (
            <>
              <div className="page-heading">
                <div>
                  <div className="eyebrow">
                    <Settings2 size={15} /> WORKSPACE CONFIGURATION
                  </div>
                  <h1>Project settings</h1>
                  <p>
                    Connect the original trained models and dataset to your
                    local backend.
                  </p>
                </div>
              </div>
              <Panel
                title="Original project archive"
                desc="Enter the full local path to your original research archive."
              >
                <form onSubmit={attach} className="settings-form">
                  <label>Archive path</label>
                  <input
                    value={path}
                    onChange={(e) => setPath(e.target.value)}
                    placeholder="D:\CN\RoadCare_Segformer+CNN.zip"
                    aria-label="Original project archive path"
                  />
                  <button
                    className="primary"
                    disabled={configuring}
                    type="submit"
                  >
                    {configuring ? "Connecting…" : "Connect project"}
                  </button>
                </form>
                {settingsError && (
                  <div className="notice warn">{settingsError}</div>
                )}
                {project && (
                  <>
                    <div className="notice success">
                      <CheckCircle2 size={18} /> Trained checkpoints and dataset
                      are connected.
                    </div>
                    <div className="stat-grid three">
                      <Stat
                        label="Unique matched samples"
                        value={format(project.matched)}
                      />
                      <Stat
                        label="Saved checkpoints"
                        value={project.checkpoints.length}
                      />
                      <Stat
                        label="Duplicate timestamp records"
                        value={project.duplicates.images}
                      />
                    </div>
                  </>
                )}
                <p className="muted">
                  Original research files are read-only. The service listens on
                  your computer; it does not upload your images to a remote AI
                  service.
                </p>
              </Panel>
              <Panel
                title="Model architecture"
                desc="The original model is preserved; no retraining or modification of weights."
              >
                <Architecture />
                <p className="muted">
                  The original combined evaluation loads the best segmentation
                  and best depth checkpoints.
                </p>
              </Panel>
            </>
          )}
          <footer>
            <span>MTSFC · Multi-Task SegFormer-CNN</span>
            <span>Local research workbench</span>
          </footer>
        </div>
      </main>
      {zoom && (
        <div
          className="modal"
          role="dialog"
          aria-modal="true"
          aria-label={zoom.name}
          onClick={() => setZoom(null)}
        >
          <div className="modal-inner" onClick={(e) => e.stopPropagation()}>
            <div className="tile-head">
              <strong>{zoom.name}</strong>
              <button
                className="icon-btn"
                aria-label="Close figure"
                onClick={() => setZoom(null)}
              >
                <X />
              </button>
            </div>
            <img src={zoom.src} alt={zoom.name} />
          </div>
        </div>
      )}
      {camera && (
        <div className="modal">
          <div className="modal-inner">
            <div className="tile-head">
              <strong>Capture road image</strong>
              <button className="icon-btn" onClick={() => setCamera(false)}>
                <X />
              </button>
            </div>
            <video ref={video} autoPlay playsInline muted />
            <button
              className="primary"
              onClick={() => {
                const v = video.current;
                if (!v?.videoWidth) return;
                const c = document.createElement("canvas");
                c.width = v.videoWidth;
                c.height = v.videoHeight;
                c.getContext("2d").drawImage(v, 0, 0);
                c.toBlob(
                  (b) => {
                    choose(
                      new File([b], "camera-capture.jpg", {
                        type: "image/jpeg",
                      }),
                    );
                    setCamera(false);
                  },
                  "image/jpeg",
                  0.95,
                );
              }}
            >
              <Camera size={18} /> Capture
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
const plotColors = "Magma";
function DepthDetail({
  decoded,
  mask,
  stats,
  lo,
  hi,
  axis,
  setAxis,
  cross,
  setCross,
}) {
  const n = decoded.n,
    pos = cross ?? Math.floor(n / 2);
  const stride = 1;
  const surface = useMemo(() => {
    const coords = [];
    for (let i = 0; i < n; i += stride) coords.push(i);
    return [
      {
        type: "surface",
        x: coords,
        y: coords,
        z: coords.map((y) =>
          coords.map((x) => (mask[y * n + x] ? decoded.d[y * n + x] : null)),
        ),
        colorscale: plotColors,
        cmin: lo,
        cmax: hi,
        connectgaps: false,
        colorbar: { title: "cm", len: 0.65 },
        hovertemplate: "x %{x} · y %{y}<br>%{z:.2f} cm<extra></extra>",
      },
    ];
  }, [decoded, mask, n, stride, lo, hi]);
  const layout = useMemo(
    () => ({
      margin: { l: 0, r: 0, t: 10, b: 10 },
      scene: {
        xaxis: { title: "Pixel x" },
        yaxis: { title: "Pixel y", autorange: "reversed" },
        zaxis: { title: "Distance (cm)" },
        aspectmode: "manual",
        aspectratio: { x: 1, y: 1, z: 0.65 },
        camera: { eye: { x: 1.45, y: 1.55, z: 1.05 } },
      },
      uirevision: "surface",
    }),
    [],
  );
  const profile = useMemo(
    () => [
      {
        type: "scatter",
        mode: "lines",
        x: Array.from({ length: n }, (_, i) => i),
        y: Array.from({ length: n }, (_, i) => {
          let j = axis === "row" ? pos * n + i : i * n + pos;
          return mask[j] ? decoded.d[j] : null;
        }),
        line: { color: "#397fd6", width: 2.5 },
        connectgaps: false,
        hovertemplate: "Pixel %{x}<br>%{y:.2f} cm<extra></extra>",
      },
    ],
    [decoded, mask, n, axis, pos],
  );

  return (
    <>
      <div className="detail-grid">
        <Panel
          title="3D masked depth surface"
          desc="Display only · rotate or zoom the original masked predictions."
        >
          {stats.count ? (
            <Plot data={surface} layout={layout} height={415} />
          ) : (
            <Empty title="No selected pothole">
              Select a different image to inspect a depth surface.
            </Empty>
          )}
          <div className="panel-foot">
            <small>
              Display grid: every {stride} pixel(s). X/Y are image pixels, not
              calibrated spatial axes.
            </small>
            <button
              className="secondary small"
              onClick={() =>
                download(npy(decoded.md, n), "masked_depth_cm.npy")
              }
            >
              <Download size={15} /> Depth matrix
            </button>
          </div>
        </Panel>
        <Panel
          title="Predicted-region summary"
          desc="Returned by Python using the original display region."
        >
          <div className="stat-table">
            {[
              ["Valid predicted pixels", format(stats.count)],
              ["Mean distance", number(stats.mean, 2) + " cm"],
              ["Median distance", number(stats.median, 2) + " cm"],
            ].map(([a, b]) => (
              <div key={a}>
                <span>{a}</span>
                <strong>{b.replace("— cm", "—")}</strong>
              </div>
            ))}
          </div>
          <p className="muted">
            The surface uses existing pixel-wise depth values. X/Y are image
            coordinates, not calibrated physical dimensions.
          </p>
        </Panel>
      </div>
      <Panel
        title="Cross-sectional depth profile"
        desc="Display only · a row or column from the original masked map."
      >
        <div className="profile-controls">
          <div className="segmented">
            <button
              className={axis === "row" ? "chosen" : ""}
              onClick={() => setAxis("row")}
            >
              Horizontal
            </button>
            <button
              className={axis === "column" ? "chosen" : ""}
              onClick={() => setAxis("column")}
            >
              Vertical
            </button>
          </div>
          <label>
            {axis === "row" ? "Row" : "Column"}{" "}
            <input
              type="range"
              min="0"
              max={n - 1}
              value={pos}
              onChange={(e) => setCross(+e.target.value)}
            />
            <b>{pos}</b>
          </label>
        </div>
        <div className="profile-grid">
          <div className="profile-image">
            <ProfileMap
              n={n}
              values={decoded.d}
              mask={mask}
              lo={lo}
              hi={hi}
              axis={axis}
              pos={pos}
            />
          </div>
          <Plot
            data={profile}
            height={255}
            layout={{
              xaxis: { title: "Image pixel coordinate", range: [0, n - 1] },
              yaxis: {
                title: "Distance (cm)",
                range: [Math.max(0, lo - 2), Math.min(122, hi + 2)],
              },
            }}
          />
        </div>
      </Panel>
    </>
  );
}
function ProfileMap({ n, values, mask, lo, hi, axis, pos }) {
  const c = useRef();
  useEffect(() => {
    if (!c.current) return;
    const src = raster(n, values, mask, "depth", lo, hi);
    c.current.width = c.current.height = n;
    const ctx = c.current.getContext("2d");
    ctx.drawImage(src, 0, 0);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    if (axis === "row") {
      ctx.moveTo(0, pos + 0.5);
      ctx.lineTo(n, pos + 0.5);
    } else {
      ctx.moveTo(pos + 0.5, 0);
      ctx.lineTo(pos + 0.5, n);
    }
    ctx.stroke();
  }, [n, values, mask, lo, hi, axis, pos]);
  return <canvas ref={c} className="map-image" />;
}
function GroundTruth({ decoded, cmp, onExpand }) {
  const gt = decoded.gt,
    n = decoded.n,
    m = cmp?.metrics,
    c = cmp?.comparison;
  if (!gt || !m) return null;
  return (
    <Panel
      title="Ground-truth comparison"
      desc="Exact metrics returned by the original Python research evaluator."
    >
      <div className="stat-grid">
        <Stat label="Segmentation IoU" value={percent(m.seg_iou_score)} />
        <Stat label="Dice score" value={percent(m.seg_dice_score)} />
        <Stat
          label="Pixel-wise MAPE"
          value={number(m.depth_mae_percent, 2)}
          unit="%"
        />
        <Stat
          label="Mean-depth percentage error"
          value={number(m.mean_depth_absolute_error_percent, 2)}
          unit="%"
        />
      </div>
      <div className="map-grid gt-maps">
        <MapTile
          name="Ground-truth mask"
          values={gt.mask}
          n={n}
          kind="mask"
          note="Original dataset annotations."
          onExpand={onExpand}
        />
        <MapTile
          name="Ground-truth depth"
          values={gt.depth}
          mask={gt.region}
          n={n}
          lo={1}
          hi={120}
          note="Original valid comparison region."
          onExpand={onExpand}
        />
        <MapTile
          name="Predicted depth at GT region"
          values={decoded.d}
          mask={gt.region}
          n={n}
          lo={1}
          hi={120}
          note="Same valid GT pothole pixels."
          onExpand={onExpand}
        />
        <MapTile
          name="Absolute percentage error"
          values={gt.ape}
          n={n}
          kind="error"
          lo={0}
          hi={100}
          note="Original APE map and fixed 0–100% color scale."
          onExpand={onExpand}
        />
      </div>
      <div className="comparison-metrics">
        {[
          ["Accuracy", percent(m.seg_accuracy)],
          ["Precision", percent(m.seg_precision)],
          ["Recall", percent(m.seg_recall)],
          ["ROC-AUC", percent(m.seg_roc_auc)],
          ["RMSPE", number(m.depth_rmse_percent, 2) + "%"],
          ["Valid GT depth pixels", format(m.valid_pothole_depth_pixels)],
          ["GT mean", number(c.gt_depth_mean_cm, 2) + " cm"],
          [
            "Predicted mean in GT region",
            number(c.pred_depth_mean_cm, 2) + " cm",
          ],
          ["Mean bias", number(c.mean_difference_pred_minus_gt_cm, 2) + " cm"],
          ["Within 5 cm", number(m.depth_accuracy_within_5cm_percent, 2) + "%"],
          [
            "Within 10 cm",
            number(m.depth_accuracy_within_10cm_percent, 2) + "%",
          ],
          [
            "Within 20 cm",
            number(m.depth_accuracy_within_20cm_percent, 2) + "%",
          ],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <b>{v.replace("—%", "—").replace("— cm", "—")}</b>
          </div>
        ))}
      </div>
      {!m.valid_pothole_depth_pixels && (
        <p className="muted">
          No valid ground-truth depth pixels in this sample. Depth evaluation is
          unavailable.
        </p>
      )}
    </Panel>
  );
}
function Dataset({ project, onSelect, go }) {
  const [query, setQuery] = useState(""),
    [split, setSplit] = useState("all"),
    [page, setPage] = useState(1),
    [data, setData] = useState(null),
    [error, setError] = useState(""),
    [loading, setLoading] = useState(false);
  useEffect(() => {
    let valid = true;
    if (!project) return;
    setLoading(true);
    setError("");
    api("/dataset?" + new URLSearchParams({ query, split, page, limit: 16 }))
      .then((d) => {
        if (valid) setData(d);
      })
      .catch((e) => {
        if (valid) setError(e.message);
      })
      .finally(() => {
        if (valid) setLoading(false);
      });
    return () => {
      valid = false;
    };
  }, [project, query, split, page]);
  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            <Database size={15} /> ORIGINAL RESEARCH DATA
          </div>
          <h1>Dataset explorer</h1>
          <p>
            Inspect the original RGB samples and compare predictions against
            ground truth.
          </p>
        </div>
      </div>
      {!project ? (
        <>
          <DatasetPreview />
          <Panel title="Connect dataset">
            <Empty icon={Database} title="Project not connected">
              Connect the original ZIP under Project settings.
            </Empty>
            <button className="primary" onClick={() => go("settings")}>
              Project settings
            </button>
          </Panel>
        </>
      ) : (
        <>
          <div className="stat-grid">
            <Stat label="RGB images" value={format(project.counts.images)} />
            <Stat
              label="Unique matched samples"
              value={format(project.matched)}
            />
            <Stat
              label="Training / validation"
              value={project.splits.train + " / " + project.splits.validation}
            />
            <Stat label="Test samples" value={format(project.splits.test)} />
          </div>
          <Panel
            title="Browse samples"
            desc="Timestamp-matched images, labels and depth arrays."
          >
            <div className="filter-row">
              <div className="search">
                <Search size={18} />
                <input
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search timestamp or filename"
                />
              </div>
              <select
                value={split}
                onChange={(e) => {
                  setSplit(e.target.value);
                  setPage(1);
                }}
              >
                <option value="all">All splits</option>
                <option value="train">Training</option>
                <option value="validation">Validation</option>
                <option value="test">Test</option>
              </select>
              <span>{data?.total ?? 0} samples</span>
            </div>
            {error && <p className="error">{error}</p>}
            {loading ? (
              <div className="empty">
                <LoaderCircle className="spin" /> Loading samples…
              </div>
            ) : (
              <div className="dataset-grid">
                {data?.items.map((s) => (
                  <button
                    key={s.key}
                    className="sample-card"
                    onClick={() => onSelect(s)}
                  >
                    <img
                      loading="lazy"
                      src={"/api/dataset/" + s.key + "/image"}
                      alt={"Road sample " + s.key}
                    />
                    <div>
                      <strong>{s.key}</strong>
                      <small>
                        {s.split} <ArrowUpRight size={14} />
                      </small>
                    </div>
                  </button>
                ))}
              </div>
            )}
            {!loading && data?.total === 0 && (
              <Empty title="No matching samples" icon={Search}>
                Try another filename or dataset split.
              </Empty>
            )}
            <div className="pagination">
              <button
                className="secondary"
                disabled={page === 1 || loading}
                onClick={() => setPage((p) => p - 1)}
              >
                <ChevronLeft size={16} /> Previous
              </button>
              <span>
                Page {page} of {Math.max(1, Math.ceil((data?.total || 0) / 16))}
              </span>
              <button
                className="secondary"
                disabled={loading || page >= Math.ceil((data?.total || 0) / 16)}
                onClick={() => setPage((p) => p + 1)}
              >
                Next <ChevronRight size={16} />
              </button>
            </div>
            <p className="muted">
              Dataset matching follows your original timestamp keys;{" "}
              {project.duplicates.images} duplicate RGB timestamps collapse to
              existing keys. The split uses seed 42 and the original 70/15/15
              procedure.
            </p>
          </Panel>
        </>
      )}
    </>
  );
}

function Metrics({ project, go, onExpand }) {
  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">
            <Activity size={15} /> RESEARCH PERFORMANCE
          </div>
          <h1>Model performance</h1>
          <p>
            Quantitative and qualitative evaluation of the
            MTSFC framework on the PothRGBD test dataset.
          </p>
        </div>
      </div>

      <PaperPerformance onExpand={onExpand} />
    </>
  );
}

createRoot(document.getElementById("root")).render(<App />);
