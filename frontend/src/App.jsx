import { useMemo, useState } from "react";
import { Activity, ArrowRight, ArrowUpRight, BarChart3, Bell, CheckCircle2, ChevronDown, CircleAlert, FileSpreadsheet, FileUp, LayoutDashboard, Search, ShieldCheck, SlidersHorizontal, Sparkles, TrendingUp, Wallet, X } from "lucide-react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis, Bar, BarChart, Line, LineChart, Legend } from "recharts";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";
const money = (n) => new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 }).format(n ?? 0);
function makeDemoCsv() {
  // One row per day with separate financial categories, so the demo exercises
  // the same multi-column mapping flow as a real bookkeeping export.
  const rows = [["date","sales_income","other_income","refunds","rent_expense","payroll_expense","utilities_expense","marketing_expense","inventory_expense"]];
  let seed = 17;
  const rand = () => { seed = (seed * 9301 + 49297) % 233280; return seed / 233280; };
  for (let day = 0; day < 150; day++) {
    const date = new Date(Date.UTC(2026, 0, 1 + day)).toISOString().slice(0,10);
    const weekday = new Date(date + "T00:00:00Z").getUTCDay();
    const weekendFactor = weekday === 0 || weekday === 6 ? .72 : 1;
    const sales = Math.round((2600 + rand() * 4200) * weekendFactor);
    const otherIncome = rand() < .13 ? Math.round(180 + rand() * 950) : 0;
    const refunds = Math.round(rand() * 420);
    const rent = day % 30 === 0 ? 4200 : 0;
    const payroll = day % 14 === 0 ? Math.round(3600 + rand() * 900) : 0;
    const utilities = Math.round(90 + rand() * 210);
    const marketing = rand() < .22 ? Math.round(250 + rand() * 700) : 0;
    const inventory = Math.round(500 + rand() * 1250);
    rows.push([date,sales,otherIncome,refunds,rent,payroll,utilities,marketing,inventory]);
  }
  // A few synthetic outliers are embedded in category columns for anomaly review.
  rows[46][1] = 18500;
  rows[93][5] = 12800;
  rows[129][8] = 9800;
  return rows.map(r => r.join(",")).join("\n");
}

function formatApiError(detail, status) {
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => {
      if (typeof item === "string") return item;
      if (item && typeof item === "object") {
        const location = Array.isArray(item.loc) ? item.loc.filter((part) => part !== "body").join(" → ") : "";
        const message = item.msg || item.message || JSON.stringify(item);
        return location ? `${location}: ${message}` : message;
      }
      return String(item);
    });
    if (messages.length) return messages.join("; ");
  }
  if (detail && typeof detail === "object") {
    return detail.message || detail.msg || JSON.stringify(detail);
  }
  return status ? `Request failed (HTTP ${status}).` : "The request failed. Please try again.";
}

async function postFile(path, file, fields = {}) {
  const form = new FormData(); form.append("file", file);
  Object.entries(fields).forEach(([k,v]) => form.append(k, String(v)));
  let response;
  try {
    response = await fetch(API + path, { method:"POST", body:form });
  } catch {
    throw new Error("Cannot reach the LabLens API. Check the backend URL and try again.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(formatApiError(body.detail ?? body, response.status));
  return body;
}

function App() {
  const [page,setPage] = useState("landing");
  const [file,setFile] = useState(null);
  const [fileName,setFileName] = useState("");
  const [mapping,setMapping] = useState(null);
  const [overview,setOverview] = useState(null);
  const [correlation,setCorrelation] = useState(null);
  const [correlationMethod,setCorrelationMethod] = useState("pearson");
  const [anomalies,setAnomalies] = useState(null);
  const [forecast,setForecast] = useState(null);
  const [scenario,setScenario] = useState(null);
  const [incomeChange,setIncomeChange] = useState(-10);
  const [expenseChange,setExpenseChange] = useState(10);
  const [scenarioHorizon,setScenarioHorizon] = useState("14");
  const [scenarioEvents,setScenarioEvents] = useState([]);
  const [nextEventId,setNextEventId] = useState(1);
  const [tab,setTab] = useState("Overview");
  const [busy,setBusy] = useState("");
  const [error,setError] = useState("");
  const [contamination,setContamination] = useState("0.02");
  const [metric,setMetric] = useState("Net cash flow");
  const [horizon,setHorizon] = useState("14");
  const [query,setQuery] = useState("");
  const [rows,setRows] = useState([]);

  async function chooseFile(nextFile) {
    if (!nextFile) return;
    setError(""); setBusy("Reading CSV");
    try {
      const result = await postFile("/api/inspect", nextFile);
      setFile(nextFile); setFileName(nextFile.name);
      setOverview(null); setCorrelation(null); setAnomalies(null); setForecast(null); setScenario(null);
      const demoDefaults = nextFile.name === "lablens_demo_transactions.csv" ? [
        {column:"sales_income",kind:"income"},{column:"other_income",kind:"income"},
        {column:"refunds",kind:"expense"},{column:"rent_expense",kind:"expense"},
        {column:"payroll_expense",kind:"expense"},{column:"utilities_expense",kind:"expense"},
        {column:"marketing_expense",kind:"expense"},{column:"inventory_expense",kind:"expense"},
      ].filter(item => result.numeric_candidates.includes(item.column)) : [];
      setMapping({date_col:result.date_col, amount_col:result.amount_col, amount_mappings:demoDefaults.length ? demoDefaults : (result.amount_col ? [{column:result.amount_col,kind:"signed"}] : []), date_candidates:result.date_candidates, numeric_candidates:result.numeric_candidates, start_date:result.start_date, end_date:result.end_date});
      setPage("workspace");
    } catch(e) { setError(e.message); }
    finally { setBusy(""); }
  }
  async function useDemo() {
    const demo = new File([makeDemoCsv()], "lablens_demo_transactions.csv", {type:"text/csv"});
    await chooseFile(demo);
  }
  async function loadOverview() {
    if (!file || !mapping) return;
    setBusy("Building financial overview"); setError("");
    try { setOverview(await postFile("/api/overview",file,{...mapping,amount_mappings:JSON.stringify(mapping.amount_mappings || [])})); }
    catch(e) { setError(e.message); }
    finally { setBusy(""); }
  }
  async function runCorrelation() {
    if (!file || !mapping) return;
    const selected = mapping.amount_mappings || [];
    if (selected.length < 2) { setError("Select at least two monetary columns in Dataset mapping to calculate correlation."); return; }
    setBusy("Calculating daily column correlations"); setError("");
    try { setCorrelation(await postFile("/api/correlation",file,{date_col:mapping.date_col,amount_col:mapping.amount_col,amount_mappings:JSON.stringify(selected)})); }
    catch(e) { setError(e.message); }
    finally { setBusy(""); }
  }

  async function runAnomalies() {
    setBusy("Analyzing transaction patterns"); setError("");
    try { setAnomalies(await postFile("/api/anomalies",file,{...mapping,amount_mappings:JSON.stringify(mapping.amount_mappings || []),contamination})); }
    catch(e) { setError(e.message); }
    finally { setBusy(""); }
  }
  async function runForecast() {
    setBusy("Evaluating financial trend"); setError("");
    try { setForecast(await postFile("/api/forecast",file,{...mapping,amount_mappings:JSON.stringify(mapping.amount_mappings || []),metric,horizon})); }
    catch(e) { setError(e.message); }
    finally { setBusy(""); }
  }
  function defaultScenarioDate() {
    if (!mapping?.end_date) return "";
    const d = new Date(mapping.end_date + "T00:00:00Z");
    d.setUTCDate(d.getUTCDate() + 1);
    return d.toISOString().slice(0,10);
  }
  function addScenarioEvent() {
    const start = defaultScenarioDate();
    const categories=mapping?.amount_mappings||[]; const first=categories.find(item=>item.kind==="income")||categories.find(item=>item.kind==="signed")||categories[0]; setScenarioEvents(events => [...events, {id:nextEventId,label:"",factor:"income_pct",category:first?.column||"",start_date:start,end_date:start,value:"10"}]);
    setNextEventId(id => id + 1);
  }
  function loadExampleScenario() {
    const base = defaultScenarioDate();
    if (!base) { setError("Upload and inspect a dataset before loading an example."); return; }
    const at = offset => {
      const date = new Date(base + "T00:00:00Z");
      date.setUTCDate(date.getUTCDate() + offset);
      return date.toISOString().slice(0,10);
    };
    const firstId = nextEventId;
    setScenarioHorizon("14");
    const categories=mapping?.amount_mappings||[];
    const choose=(kind,hint)=>categories.find(item=>item.kind===kind&&item.column.toLowerCase().includes(hint))?.column||categories.find(item=>item.kind===kind)?.column||categories.find(item=>item.kind==="signed")?.column||categories[0]?.column||"";
    const incomeCategory=choose("income","sales"), expenseCategory=choose("expense","marketing"), equipmentCategory=choose("expense","equipment")||expenseCategory;
    setScenarioEvents([
      {id:firstId,label:"Marketing campaign",factor:"income_pct",category:incomeCategory,start_date:at(2),end_date:at(4),value:"25"},
      {id:firstId+1,label:"Supplier price increase",factor:"expense_pct",category:expenseCategory,start_date:at(6),end_date:at(9),value:"12"},
      {id:firstId+2,label:"Equipment purchase",factor:"one_time_expense",category:equipmentCategory,start_date:at(11),end_date:at(11),value:"3500000"},
    ]);
    setNextEventId(firstId+3);
    setScenario(null);
    setError("");
  }
  function updateScenarioEvent(id, patch) {
    setScenarioEvents(events => events.map(event => event.id === id ? {...event,...patch} : event));
  }
  function removeScenarioEvent(id) {
    setScenarioEvents(events => events.filter(event => event.id !== id));
  }
  async function runScenario() {
    if (!file || !mapping) return;
    if (!scenarioEvents.length) { setError("Add at least one scenario event before running the simulation."); return; }
    if (scenarioEvents.some(event => !event.start_date || !event.value || (event.factor.includes("pct") && (!Number.isFinite(Number(event.value)) || Number(event.value)<-100 || Number(event.value)>300)) || (event.factor.startsWith("one_time") && Number(event.value)<0))) {
      setError("Check each scenario event: dates and values are required; percentages must be between -100% and 300%, and one-time amounts cannot be negative."); return;
    }
    setBusy("Simulating dated cash-flow events"); setError("");
    const events = scenarioEvents.map(({label,factor,category,start_date,end_date,value}) => ({label,factor,category,start_date,end_date:factor.startsWith("one_time")?start_date:(end_date||start_date),value:Number(value)}));
    try {
      setScenario(await postFile("/api/scenario",file,{date_col:mapping.date_col,amount_col:mapping.amount_col,amount_mappings:JSON.stringify(mapping.amount_mappings || []),horizon:scenarioHorizon,scenario_events:JSON.stringify(events)}));
    } catch(e) { setError(e.message); }
    finally { setBusy(""); }
  }
  async function downloadReport() {
    if (!file || !mapping) return;
    const sections = {overview:!!overview, anomalies:!!anomalies, forecast:!!forecast, scenario:!!scenario, correlation:!!correlation};
    if (!Object.values(sections).some(Boolean)) { setError("Run at least one analysis before generating a PDF report."); return; }
    setBusy("Preparing your PDF report"); setError("");
    const form = new FormData();
    form.append("file",file);
    form.append("date_col",mapping.date_col);
    form.append("amount_col",mapping.amount_col);
    form.append("amount_mappings",JSON.stringify(mapping.amount_mappings || []));
    form.append("report_sections",JSON.stringify(sections));
    form.append("contamination",anomalies?.contamination ?? contamination);
    form.append("metric",forecast?.metric || metric);
    form.append("horizon",forecast?.future?.length || horizon);
    form.append("scenario_horizon",scenario?.horizon || scenarioHorizon);
    form.append("scenario_events",JSON.stringify(scenario?.events || []));
    try {
      const response = await fetch(API + "/api/report",{method:"POST",body:form});
      if (!response.ok) {
        const body = await response.json().catch(()=>({}));
        throw new Error(formatApiError(body.detail ?? body,response.status));
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "lablens_financial_review.pdf";
      document.body.appendChild(anchor); anchor.click(); anchor.remove();
      URL.revokeObjectURL(url);
    } catch(e) { setError(e.message); }
    finally { setBusy(""); }
  }
  const filtered = useMemo(() => (anomalies?.review || []).filter(r => JSON.stringify(r).toLowerCase().includes(query.toLowerCase())),[anomalies,query]);
  const anomalyVisuals = useMemo(() => {
    const summary = anomalies?.category_summary || [], rows = anomalies?.review || [];
    const categories = summary.map(item=>item.category), byDate = new Map();
    (anomalies?.category_timeline || []).forEach(row => {
      if (!byDate.has(row.date)) byDate.set(row.date,{date:row.date});
      byDate.get(row.date)[row.category] = row.count;
    });
    const scoresByCategory = categories.map(category => {
      const values = rows.filter(row=>row.category===category).map(row=>Number(row.anomaly_score)).filter(Number.isFinite);
      const min=values.length?Math.min(...values):0, max=values.length?Math.max(...values):1, span=Math.max(max-min,1e-6);
      return {category,data:Array.from({length:5},(_,i)=>({label:(min+span*i/5).toFixed(3),count:values.filter(v=>v>=min+span*i/5&&(i===4?v<=min+span*(i+1)/5:v<min+span*(i+1)/5)).length}))};
    });
    return {summary,categories,timeline:[...byDate.values()].sort((a,b)=>a.date.localeCompare(b.date)),scoresByCategory};
  },[anomalies]);
  const scenarioCategoryCharts = useMemo(() => {
    const rows=scenario?.category_daily||[];
    return [...new Set(rows.map(row=>row.category))].map(category=>({category,kind:rows.find(row=>row.category===category)?.kind||"expense",data:rows.filter(row=>row.category===category).sort((a,b)=>a.date.localeCompare(b.date))}));
  },[scenario]);
  const columnForecastChartData = useMemo(() => {
    const series = (forecast?.column_forecasts || []).filter(item => !item.error && item.future?.length);
    const byDate = new Map();
    series.forEach(item => item.future.forEach(point => {
      if (!byDate.has(point.date)) byDate.set(point.date, {date:point.date});
      byDate.get(point.date)[item.column] = point.predicted_amount;
    }));
    return {series, data:[...byDate.values()].sort((a,b)=>a.date.localeCompare(b.date))};
  },[forecast]);

  if (page === "landing") return <main className="landing">
    <nav className="topnav"><a className="brand" href="#"><span className="brand-mark">◈</span> LabLens</a><div className="landing-nav-links"><a href="#why-lablens">Why LabLens</a><a href="#architecture">Architecture</a></div><button className="nav-cta" onClick={()=>setPage("workspace")}>Open workspace <ArrowUpRight size={16}/></button></nav>
    {error && <div className="error"><CircleAlert size={18}/>{error}<button onClick={()=>setError("")}><X size={16}/></button></div>}
    {busy && <div className="busy"><span className="spinner"/>{busy}…</div>}
    <section className="hero"><div className="hero-copy"><div className="eyebrow"><span className="pulse"/> FINANCIAL INTELLIGENCE WORKSPACE</div><h1>See the story<br/>behind every<br/><em>transaction.</em></h1><p>Understand financial activity, surface unusual patterns, and explore where your cash flow may be heading — all in one focused workspace.</p><div className="hero-actions"><button className="primary" onClick={()=>setPage("workspace")}>Start exploring <ArrowRight size={17}/></button><button className="secondary" onClick={useDemo}>Try demo dataset <FileSpreadsheet size={17}/></button></div><small>Interactive demo · Synthetic data · No bank connection required</small></div>
      <div className="preview"><div className="preview-head"><span><i/> LABLENS / FINANCIAL OVERVIEW</span><b>DEMO PREVIEW</b></div><h3>Your finances, in focus.</h3><div className="preview-stats"><div><small>Cash flow trend</small><strong>+12.8%</strong><span>vs. previous period</span></div><div><small>Transactions</small><strong>1,284</strong><span>across 30 days</span></div></div><div className="preview-bars">{[38,52,44,65,56,76,68,91,82,100].map((v,i)=><i key={i} style={{height:v+"%"}}/>)}</div><div className="preview-alert"><CircleAlert size={19}/><div><b>Unusual activity detected</b><small>Review transactions that differ from normal patterns.</small></div><span>Review</span></div></div>
    </section>
    <section className="problem-section" id="why-lablens">
      <div className="problem-heading"><div className="eyebrow">THE FINANCIAL VISIBILITY GAP</div><h2>Small financial problems<br/>can become hard decisions.</h2><p>When transactions live across spreadsheets and payment records, it is difficult to spot pressure building in cash flow, understand unusual activity, or see what may happen next.</p></div>
      <div className="stat-grid">
        <article className="stat-card"><strong>75%</strong><p>of surveyed US small employer firms cited rising costs of goods, services, or wages as a financial challenge.</p></article>
        <article className="stat-card"><strong>56%</strong><p>reported difficulty paying operating expenses such as payroll, rent, or inventory.</p></article>
        <article className="stat-card"><strong>51%</strong><p>reported uneven cash flow as a financial challenge.</p></article>
      </div>
      <p className="stat-source">Source: Federal Reserve Banks, 2025 Report on Employer Firms (2024 Small Business Credit Survey; 7,653 responses). US employer-firm sample; figures are not Indonesia-specific. <a href="https://www.fedsmallbusiness.org/reports/survey/2025/2025-report-on-employer-firms" target="_blank" rel="noreferrer">Read the report <ArrowUpRight size={12}/></a></p>
    </section>
    <section className="solution-section"><div className="eyebrow">WHY LABLENS</div><h2>Turn scattered records into<br/>a clearer financial picture.</h2><p className="solution-lead">LabLens brings practical analysis into one lightweight workspace. It does not replace an accountant or guarantee outcomes; it helps people review the numbers and explore informed next steps.</p><div className="solution-grid">
      <article><span className="solution-number">01</span><Wallet/><h3>See the whole picture</h3><p>Bring income, expenses, transaction activity, and net cash flow together from a single CSV upload.</p></article>
      <article><span className="solution-number">02</span><ShieldCheck/><h3>Know what to review</h3><p>Surface unusual transactions for human investigation instead of manually scanning every row.</p></article>
      <article><span className="solution-number">03</span><TrendingUp/><h3>Explore what comes next</h3><p>Compare short-term forecasts with dated what-if events, then export the analyses you ran.</p></article>
    </div></section>
    <section className="feature-section"><div><div className="eyebrow">BUILT FOR CLARITY</div><h2>One workspace.<br/>Four useful capabilities.</h2><p>Designed for small businesses, online sellers, and finance administrators who work with transaction exports.</p></div><div className="feature-grid"><article><Wallet/><h3>Monitor activity</h3><p>See income, expenses, net cash flow, and transaction patterns in one place.</p></article><article><ShieldCheck/><h3>Investigate anomalies</h3><p>Surface unusual transactions and review the evidence behind each flag.</p></article><article><TrendingUp/><h3>Explore financial trends</h3><p>Estimate short-term cash-flow direction and validate it against simple baselines.</p></article></div></section>
    <section className="architecture-section" id="architecture">
      <div className="architecture-heading"><div><div className="eyebrow">UNDER THE HOOD</div><h2>Simple architecture.<br/>Purpose-built technology.</h2><p>A React client communicates with a FastAPI service through HTTPS REST endpoints. The backend processes uploaded CSV data, runs analytics, and generates reports.</p></div><span className="architecture-tag">TECHNICAL ARCHITECTURE</span></div>
      <div className="architecture-flow">
        <div className="architecture-node user-node"><small>USER</small><h3>Browser</h3><p>Desktop / Laptop</p></div>
        <div className="architecture-connector"><span>HTTPS</span><b>→</b></div>
        <div className="architecture-node frontend-node"><small>FRONTEND</small><h3>React Web App</h3><div className="tech-chips"><span>React 18</span><span>Vite</span><span>Recharts</span><span>CSS</span></div><div className="node-divider"/><small>RESPONSIBILITIES</small><ul><li>Dashboard UI</li><li>CSV upload and analysis</li><li>What-If scenario controls</li><li>PDF report download</li></ul></div>
        <div className="architecture-connector"><span>REST API / JSON</span><b>↔</b></div>
        <div className="architecture-node backend-node"><small>BACKEND</small><h3>FastAPI Service</h3><div className="tech-chips"><span>FastAPI</span><span>Python 3.11</span></div><div className="node-divider"/><div className="backend-details"><div><small>API ENDPOINTS</small><code>/api/inspect</code><code>/api/overview</code><code>/api/anomalies</code><code>/api/forecast</code><code>/api/scenario</code><code>/api/report</code></div><div><small>LIBRARIES</small><b>pandas · NumPy</b><b>scikit-learn</b><p>Isolation Forest, Ridge Regression</p><b>ReportLab</b><p>PDF generation</p><b>Matplotlib</b><p>Charts and visualization</p></div></div></div>
        <div className="architecture-connector storage-connector"><b>↔</b></div>
        <div className="architecture-node storage-node"><small>FILE STORAGE</small><h3>Temporary storage</h3><p>Uploaded CSV<br/>per session</p></div>
      </div>
      <div className="deployment-block"><small>DEPLOYMENT</small><div className="deployment-flow"><div><b>GitHub</b><span>Source repository</span></div><i>→</i><div><b>GitHub Actions</b><span>CI · Build · Tests</span></div><i>→</i><div className="render-targets"><div><b>Render · Static Site</b><span>React frontend</span></div><div><b>Render · Web Service</b><span>FastAPI backend</span></div></div></div></div>
      <p className="architecture-caption">The uploaded CSV is processed by the API for the current session. LabLens does not connect directly to bank accounts.</p>
    </section>
    <section className="how"><div><div className="eyebrow">HOW IT WORKS</div><h2>Upload. Understand. Act.</h2></div><div className="steps"><p><b>01</b> Upload a transaction CSV</p><p><b>02</b> Review patterns and unusual activity</p><p><b>03</b> Explore trends and export findings</p></div></section>
    <footer>LabLens · An analytical decision-support tool. Anomaly flags are not proof of fraud. Forecasts and scenarios are estimates.</footer>
  </main>;

  return <div className="app-shell"><aside className="sidebar"><a className="brand" onClick={()=>setPage("landing")}><span className="brand-mark">◈</span> LabLens</a><div className="side-label">WORKSPACE</div>{["Overview","Anomaly investigation","Financial trends","What-If Simulator","Reports"].map((name,i)=><button key={name} className={tab===name?"side-link active":"side-link"} onClick={()=>setTab(name)}>{[LayoutDashboard,CircleAlert,TrendingUp,SlidersHorizontal,FileSpreadsheet].map((Icon,j)=>j===i?<Icon size={17} key={j}/>:null)}{name}</button>)}<div className="side-bottom"><div className="side-label">DATA SOURCE</div><div className="source-card"><FileSpreadsheet size={18}/><div><b>{fileName || "No dataset selected"}</b><small>{file ? "Ready for analysis" : "Upload or choose demo data"}</small></div></div><button className="side-link" onClick={()=>setPage("landing")}>← Back to landing</button></div></aside>
    <main className="workspace"><header className="workspace-head"><div><div className="eyebrow">FINANCIAL WORKSPACE</div><h1>Transaction intelligence</h1><p>A clearer view of activity, irregularities, and cash-flow trends.</p></div><div className="head-actions"><span className="status"><i/> Workspace</span><label className="upload-btn"><FileUp size={16}/> Upload CSV<input type="file" accept=".csv,text/csv" onChange={e=>chooseFile(e.target.files?.[0])}/></label></div></header>
      {error && <div className="error"><CircleAlert size={18}/>{error}<button onClick={()=>setError("")}><X size={16}/></button></div>}
      {busy && <div className="busy"><span className="spinner"/>{busy}…</div>}
      {!file && <section className="empty-state"><div className="empty-icon"><FileSpreadsheet size={27}/></div><h2>Choose a dataset to get started</h2><p>Your financial workspace stays empty until you upload your own records or explicitly load the synthetic demo.</p><div className="empty-actions"><label className="primary">Upload your CSV <input type="file" accept=".csv,text/csv" onChange={e=>chooseFile(e.target.files?.[0])}/></label><button className="secondary" onClick={useDemo}>Load demo CSV dataset</button></div><small>Required: a date/time column and a numeric signed amount column (income positive, expenses negative).</small></section>}
      {file && <>{tab==="Overview" && <section className="mapping">
        <div className="mapping-heading"><div><b>Dataset mapping</b><small>Select the date field and map one or more money columns into income or expense categories.</small></div><button className="primary compact" onClick={loadOverview}>Analyze dataset <ArrowRight size={15}/></button></div>
        <div className="mapping-fields multi-mapping"><label>Date column<select value={mapping?.date_col||""} onChange={e=>setMapping({...mapping,date_col:e.target.value})}>{(mapping?.date_candidates||[]).map(c=><option key={c}>{c}</option>)}</select></label></div>
        <div className="amount-mapping-head"><span>MONETARY COLUMN</span><span>CLASSIFICATION</span><span>INCLUDE</span></div>
        <div className="amount-mapping-list">{(mapping?.numeric_candidates||[]).map(column=>{const selected=(mapping?.amount_mappings||[]).find(item=>item.column===column);return <div className="amount-mapping-row" key={column}><b>{column}</b><select aria-label={"Classification for "+column} value={selected?.kind||"signed"} onChange={e=>setMapping({...mapping,amount_mappings:(mapping.amount_mappings||[]).map(item=>item.column===column?{...item,kind:e.target.value}:item)})} disabled={!selected}><option value="signed">Signed amount (+ / −)</option><option value="income">Income</option><option value="expense">Expense</option></select><label className="mapping-check"><input type="checkbox" checked={!!selected} onChange={e=>setMapping({...mapping,amount_mappings:e.target.checked?[...(mapping.amount_mappings||[]),{column,kind:"signed"}]:(mapping.amount_mappings||[]).filter(item=>item.column!==column)})}/><span>{selected?"Included":"Add column"}</span></label></div>})}</div>
        <small className="mapping-hint">Use “Signed amount” when income is positive and expenses are negative. Choose “Income” or “Expense” when your CSV stores each category in separate positive-value columns.</small>
      </section>}      <div className="tab-title">{tab}</div>
      {tab==="Overview" && <>{overview ? <><div className="metrics"><Metric icon={Wallet} label="Total income" value={"$"+money(overview.income)}/><Metric icon={ArrowUpRight} label="Total expenses" value={"$"+money(overview.expenses)}/><Metric icon={Activity} label="Net cash flow" value={"$"+money(overview.net_cash_flow)}/><Metric icon={FileSpreadsheet} label="Transactions" value={money(overview.valid_transactions)}/></div><div className="panel"><div className="panel-head"><div><h3>Daily net cash flow</h3><small>{overview.start_date.slice(0,10)} — {overview.end_date.slice(0,10)}</small></div><span className="tag">HISTORICAL</span></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={overview.daily_cashflow}><defs><linearGradient id="cashfill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#315ee8" stopOpacity={.22}/><stop offset="95%" stopColor="#315ee8" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#edf0f5" vertical={false}/><XAxis dataKey="date" tick={{fontSize:11,fill:"#8a93a3"}} tickLine={false} axisLine={false} minTickGap={30}/><YAxis tick={{fontSize:11,fill:"#8a93a3"}} tickLine={false} axisLine={false} tickFormatter={value=>"$"+money(value)}/><Tooltip formatter={value=>"$"+money(value)}/><Area dataKey="amount" stroke="#315ee8" fill="url(#cashfill)" strokeWidth={2} /></AreaChart></ResponsiveContainer></div></div><div className="panel correlation-panel"><div className="panel-head"><div><h3>Financial column correlation</h3><small>Compare how selected income and expense categories move together over time.</small></div><button className="primary compact" onClick={runCorrelation} disabled={(mapping?.amount_mappings||[]).length<2 || !!busy}>Calculate correlation <ArrowRight size={14}/></button></div><p className="correlation-explainer">Pearson measures linear co-movement; Spearman compares rank patterns. Values range from −1 to +1. Correlation does not establish causation.</p>{correlation ? <><div className="correlation-meta">{correlation.observations} daily observations · {correlation.period_start} to {correlation.period_end}</div><div className="correlation-method"><button className={correlationMethod==="pearson"?"active":""} onClick={()=>setCorrelationMethod("pearson")}>Pearson</button><button className={correlationMethod==="spearman"?"active":""} onClick={()=>setCorrelationMethod("spearman")}>Spearman</button></div><div className="correlation-table-wrap"><table className="correlation-table"><thead><tr><th>Column</th>{correlation.columns.map(col=><th key={col} title={col}>{col}</th>)}</tr></thead><tbody>{correlation[correlationMethod].map(row=><tr key={row.column}><th>{row.column}</th>{row.values.map((value,i)=><td key={i}><span className={value===null?"corr-neutral":value>=.4?"corr-positive":value<=-.4?"corr-negative":"corr-neutral"}>{value===null?"—":value.toFixed(2)}</span></td>)}</tr>)}</tbody></table></div><div className="correlation-pairs"><b>Strongest relationships</b>{correlation.pairs.slice(0,5).map(pair=><div key={pair.first+"-"+pair.second}><span>{pair.first} <i>↔</i> {pair.second}</span><strong>{pair.pearson===null?"N/A":pair.pearson.toFixed(2)}</strong><small>{pair.strength}</small></div>)}</div><small className="correlation-note">Correlation is calculated from daily totals. Missing category values are treated as zero. It describes historical co-movement, not a causal or predictive relationship.</small></> : <div className="correlation-empty"><BarChart3 size={20}/><span>Select at least two monetary columns above, then calculate to inspect their historical relationships.</span></div>}</div></> : <EmptyPrompt title="Your financial overview is ready when you are" text="Analyze the selected dataset to calculate income, expenses, cash flow, and transaction activity." action="Analyze dataset" onClick={loadOverview}/>}</>}
      {tab==="Anomaly investigation" && <div className="panel"><div className="panel-head"><div><h3>Transactions worth reviewing</h3><small>Review transactions that differ from typical activity.</small></div></div><div className="control-row"><label>Expected share of unusual transactions<select value={contamination} onChange={e=>setContamination(e.target.value)}><option value=".01">1%</option><option value=".02">2%</option><option value=".03">3%</option><option value=".05">5%</option><option value=".1">10%</option></select></label><button className="primary compact" onClick={runAnomalies}>Analyze transactions</button></div>{anomalies && <><div className="metrics compact-metrics"><Metric label="Flagged for review" value={anomalies.flagged_count}/><Metric label="Share of transactions" value={(100*anomalies.flagged_count/anomalies.total_count).toFixed(1)+"%"}/></div><div className="anomaly-category-summary">{anomalyVisuals.summary.map(item=><div className="category-stat" key={item.category}><b>{item.category}</b><strong>{item.flagged_count} flagged</strong><small>{item.total_count} transactions · {item.flagged_share.toFixed(1)}% flagged</small></div>)}</div><div className="panel anomaly-chart-panel"><div className="panel-head"><div><h3>Flagged activity by category</h3><small>Daily review count for each monetary category.</small></div><span className="tag">CATEGORY TIMELINE</span></div><div className="chart anomaly-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={anomalyVisuals.timeline}><CartesianGrid stroke="#edf0f5" vertical={false}/><XAxis dataKey="date" tick={{fontSize:10,fill:"#8a93a3"}} tickLine={false} axisLine={false} minTickGap={24}/><YAxis allowDecimals={false}/><Tooltip/><Legend/>{anomalyVisuals.categories.map((category,index)=><Line key={category} type="monotone" dataKey={category} name={category} stroke={["#315ee8","#16a37c","#d68a32","#8a69d6","#d45d79"][index%5]} dot={false}/>)}</LineChart></ResponsiveContainer></div></div><div className="anomaly-score-grid">{anomalyVisuals.scoresByCategory.map((item,index)=><div className="panel anomaly-chart-panel" key={item.category}><div className="panel-head"><div><h3>{item.category}</h3><small>Anomaly score distribution</small></div></div><div className="chart anomaly-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={item.data}><CartesianGrid stroke="#edf0f5" vertical={false}/><XAxis dataKey="label"/><YAxis allowDecimals={false}/><Tooltip/><Bar dataKey="count" name="Review items" fill={["#5478df","#16a37c","#d68a32","#8a69d6"][index%4]}/></BarChart></ResponsiveContainer></div></div>)}</div><div className="review-list-head"><b>Review queue</b><span>{filtered.length} displayed · up to 500 returned</span></div><input className="search" placeholder="Search review queue…" value={query} onChange={e=>setQuery(e.target.value)}/><div className="table-wrap"><table><thead><tr><th>Date</th><th>Amount</th><th>Status</th><th>Score</th></tr></thead><tbody>{filtered.map((r,i)=><tr key={i}><td>{r.date}</td><td>${money(r.amount)}</td><td><span className="review-pill">Review</span></td><td>{Number(r.anomaly_score).toFixed(3)}</td></tr>)}</tbody></table></div></>}</div>}
      {tab==="Financial trends" && <div className="panel"><div className="panel-head"><div><h3>Financial trend prediction</h3><small>Ridge regression with time and weekday effects, checked against simple baselines.</small></div></div><div className="control-row"><label>Trend<select value={metric} onChange={e=>setMetric(e.target.value)}>{["Net cash flow","Income","Expenses"].map(v=><option key={v}>{v}</option>)}</select></label><label>Forecast horizon<select value={horizon} onChange={e=>setHorizon(e.target.value)}>{[7,14,21,30].map(v=><option key={v} value={v}>{v} days</option>)}</select></label><button className="primary compact" onClick={runForecast}>Generate forecast</button></div>{forecast && <><div className="metrics compact-metrics"><Metric label="Trend model MAE" value={"$"+money(forecast.metrics.trend_mae)}/><Metric label="Last-day baseline MAE" value={"$"+money(forecast.metrics.naive_mae)}/><Metric label="Weekly baseline MAE" value={"$"+money(forecast.metrics.seasonal_mae)}/></div><div className={forecast.metrics.trend_mae<Math.min(forecast.metrics.naive_mae,forecast.metrics.seasonal_mae)?"notice success":"notice"}>{forecast.metrics.trend_mae<Math.min(forecast.metrics.naive_mae,forecast.metrics.seasonal_mae)?"Trend model outperformed the best baseline on the holdout period.":"Trend model did not outperform the best simple baseline. Treat the estimate as low-confidence."}</div>{columnForecastChartData.series.length>0 && <div className="panel forecast-category-panel"><div className="panel-head"><div><h3>Category-level forecasts</h3><small>Each selected monetary column is forecast independently.</small></div><span className="tag">{columnForecastChartData.series.length} SERIES</span></div><div className="chart forecast-category-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={columnForecastChartData.data} margin={{top:12,right:12,left:8,bottom:4}}><CartesianGrid stroke="#edf0f5" vertical={false}/><XAxis dataKey="date" tick={{fontSize:10,fill:"#8a93a3"}} tickLine={false} axisLine={false} minTickGap={28}/><YAxis tick={{fontSize:10,fill:"#8a93a3"}} tickLine={false} axisLine={false} tickFormatter={value=>"$"+money(value)}/><Tooltip formatter={value=>"$"+money(value)} labelStyle={{color:"#344258"}}/><Legend wrapperStyle={{fontSize:10,paddingTop:12}}/>{columnForecastChartData.series.map((item,index)=><Line key={item.column} type="monotone" dataKey={item.column} name={item.column} stroke={["#315ee8","#16a37c","#d68a32","#8a69d6","#d45d79","#4e9bb8","#7b8798","#b19a42"][index%8]} strokeWidth={2} dot={false} connectNulls />)}</LineChart></ResponsiveContainer></div><small className="correlation-note">These are separate estimates for each mapped column. Expense columns are displayed as positive expense amounts; signed columns retain their sign.</small>{columnForecastChartData.series.some(item=>item.error) && <div className="notice">{columnForecastChartData.series.filter(item=>item.error).map(item=>item.column+": "+item.error).join(" · ")}</div>}</div>}<div className="table-wrap"><table><thead><tr><th>Date</th><th>Predicted amount</th></tr></thead><tbody>{forecast.future.map(r=><tr key={r.date}><td>{r.date}</td><td>${money(r.predicted_amount)}</td></tr>)}</tbody></table></div></>}</div>}
      {tab==="What-If Simulator" && <div className="panel">
        <div className="panel-head"><div><h3>Event-based cash flow simulator</h3><small>Build multiple dated business events and inspect their combined impact.</small></div><span className="tag">SCENARIO LAB</span></div>
        <div className="scenario-intro">Add one or more events to specific dates or date ranges. Percentage changes adjust the forecast for the selected period; one-time events add a single cash movement.</div>
        <div className="scenario-toolbar"><label className="scenario-horizon">Forecast period<select value={scenarioHorizon} onChange={e=>{setScenarioHorizon(e.target.value);setScenario(null);}}>{[7,14,21,30].map(v=><option key={v} value={v}>{v} days</option>)}</select></label><div className="scenario-actions"><button className="secondary compact" onClick={loadExampleScenario}><Sparkles size={14}/> Load example</button><button className="secondary compact" onClick={addScenarioEvent}><SlidersHorizontal size={14}/> Add event</button></div></div>
        {!scenarioEvents.length && <div className="scenario-empty"><SlidersHorizontal size={22}/><b>No scenario events yet</b><span>Add a dated event such as a sales campaign, supplier price increase, or one-time purchase.</span><button className="primary compact" onClick={addScenarioEvent}>Create first event</button></div>}
        <div className="scenario-event-list">{scenarioEvents.map((event,index)=><div className="scenario-event" key={event.id}>
          <div className="scenario-event-top"><b>Event {index+1}</b><button className="remove-event" onClick={()=>removeScenarioEvent(event.id)}><X size={14}/> Remove</button></div>
          <div className="scenario-event-grid">
            <label>Event name<input value={event.label} placeholder="e.g. Weekend promotion" onChange={e=>updateScenarioEvent(event.id,{label:e.target.value})}/></label>
            <label>Financial factor<select value={event.factor} onChange={e=>{const factor=e.target.value,kind=factor.includes("income")?"income":"expense",cats=mapping?.amount_mappings||[],match=cats.find(item=>item.kind===kind)||cats.find(item=>item.kind==="signed")||cats[0];updateScenarioEvent(event.id,{factor,category:match?.column||"",end_date:event.start_date});}}><option value="income_pct">Income change (%)</option><option value="expense_pct">Expense change (%)</option><option value="one_time_income">One-time income ($)</option><option value="one_time_expense">One-time expense ($)</option></select></label><label>Target category<select value={event.category||""} onChange={e=>updateScenarioEvent(event.id,{category:e.target.value})}>{(mapping?.amount_mappings||[]).filter(item=>item.kind===(event.factor.includes("income")?"income":"expense")||item.kind==="signed").map(item=><option key={item.column} value={item.column}>{item.column}</option>)}</select></label>
            <label>Start date<input type="date" min={mapping?.end_date ? (()=>{const d=new Date(mapping.end_date+"T00:00:00Z");d.setUTCDate(d.getUTCDate()+1);return d.toISOString().slice(0,10)})() : undefined} value={event.start_date} onChange={e=>updateScenarioEvent(event.id,{start_date:e.target.value,end_date:event.factor.startsWith("one_time")?e.target.value:(event.end_date<e.target.value?e.target.value:event.end_date)})}/></label>
            {!event.factor.startsWith("one_time") && <label>End date<input type="date" min={event.start_date||undefined} value={event.end_date} onChange={e=>updateScenarioEvent(event.id,{end_date:e.target.value})}/></label>}
            <label>{event.factor.includes("pct")?"Adjustment (%)":"Amount ($)"}<input type="number" min={event.factor.includes("pct")?-100:0} max={event.factor.includes("pct")?300:1000000000000} step={event.factor.includes("pct")?5:1000} value={event.value} onChange={e=>updateScenarioEvent(event.id,{value:e.target.value})}/></label>
          </div>
          <small className="event-help">{event.factor==="income_pct"?"Changes forecast income on every selected day.":event.factor==="expense_pct"?"Changes forecast expenses on every selected day.":event.factor==="one_time_income"?"Adds a one-time cash inflow on the start date.":"Adds a one-time cash outflow on the start date."}</small>
        </div>)}</div>
        {scenarioEvents.length>0 && <button className="primary compact run-scenario" onClick={runScenario} disabled={!!busy}>Run combined simulation <ArrowRight size={15}/></button>}
        {scenario && <><div className="scenario-result-head"><div><h3>Projected impact</h3><small>{scenario.events.length} event(s) · next {scenario.horizon} days</small></div><span className="tag">ESTIMATED</span></div>
          <div className="metrics compact-metrics"><Metric label="Baseline net cash flow" value={"$"+money(scenario.baseline.net_cash_flow)}/><Metric label="Scenario net cash flow" value={"$"+money(scenario.scenario.net_cash_flow)}/><Metric label="Net impact" value={(scenario.scenario.net_cash_flow-scenario.baseline.net_cash_flow>=0?"+":"−")+"$"+money(Math.abs(scenario.scenario.net_cash_flow-scenario.baseline.net_cash_flow))}/></div>
          <div className="scenario-breakdown"><div><small>Scenario income</small><b>${money(scenario.scenario.income)}</b></div><div><small>Scenario expenses</small><b>${money(scenario.scenario.expenses)}</b></div></div>
          
          <div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={scenario.daily}><CartesianGrid stroke="#edf0f5" vertical={false}/><XAxis dataKey="date" tick={{fontSize:10,fill:"#8a93a3"}} tickLine={false} axisLine={false} minTickGap={25}/><YAxis tick={{fontSize:10,fill:"#8a93a3"}} tickLine={false} axisLine={false} tickFormatter={value=>"$"+money(value)}/><Tooltip formatter={(value)=>"$"+money(value)}/><Line type="stepAfter" dataKey="baseline_net" name="Baseline net cash flow" stroke="#8a96aa" strokeWidth={2} dot={false}/><Line type="stepAfter" dataKey="scenario_net" name="Scenario net cash flow" stroke="#315ee8" strokeWidth={2.5} dot={{r:3}} activeDot={{r:5}}/></LineChart></ResponsiveContainer></div>
          <div className="scenario-chart-grid">{scenarioCategoryCharts.map(item=><div className="panel scenario-chart-panel" key={item.category}><div className="panel-head"><div><h3>{item.category}</h3><small>{item.kind} · baseline versus scenario</small></div><span className="tag">CATEGORY</span></div><div className="chart scenario-detail-chart"><ResponsiveContainer width="100%" height="100%"><AreaChart data={item.data}><CartesianGrid stroke="#edf0f5" vertical={false}/><XAxis dataKey="date" tick={{fontSize:10,fill:"#8a93a3"}} tickLine={false} axisLine={false} minTickGap={22}/><YAxis tickFormatter={v=>"$"+money(v)}/><Tooltip formatter={v=>"$"+money(v)}/><Legend/><Area type="monotone" dataKey="baseline" name="Baseline" stroke="#9aa5b6" fill="#e9edf3" fillOpacity={.65}/><Area type="monotone" dataKey="scenario" name="Scenario" stroke={item.kind==="income"?"#315ee8":"#d68a32"} fill={item.kind==="income"?"#dce6ff":"#ffecd0"} fillOpacity={.55}/></AreaChart></ResponsiveContainer></div></div>)}</div><div className="table-wrap"><table><thead><tr><th>Category</th><th>Type</th><th>Baseline</th><th>Scenario</th><th>Impact</th></tr></thead><tbody>{(scenario.category_totals||[]).map(item=><tr key={item.category}><td>{item.category}</td><td>{item.kind}</td><td>{"$"+money(item.baseline)}</td><td>{"$"+money(item.scenario)}</td><td>{(item.impact>=0?"+":"−")+"$"+money(Math.abs(item.impact))}</td></tr>)}</tbody></table></div><div className="table-wrap"><table><thead><tr><th>Date</th><th>Baseline</th><th>Scenario</th><th>Impact</th></tr></thead><tbody>{scenario.daily.filter(day=>Math.abs(day.difference)>0.001).map(day=><tr key={day.date}><td>{day.date}</td><td>${money(day.baseline_net)}</td><td>${money(day.scenario_net)}</td><td>{day.difference>=0?"+":"−"}${money(Math.abs(day.difference))}</td></tr>)}</tbody></table></div>
        </>}
      </div>}
      {tab==="Reports" && <div className="panel"><div className="panel-head"><div><h3>Financial review report</h3><small>Generate a polished PDF containing only analyses you have actually run.</small></div><span className="tag">PDF EXPORT</span></div>{overview || correlation || anomalies || forecast || scenario ? <div className="report-content"><p className="report-copy">Dataset: <b>{fileName}</b><br/>Included sections are selected automatically from your completed workspace analyses.</p><div className="report-sections">{overview && <span><CheckCircle2 size={14}/> Financial overview</span>}{correlation && <span><CheckCircle2 size={14}/> Financial column correlation</span>}{anomalies && <span><CheckCircle2 size={14}/> Anomaly investigation</span>}{forecast && <span><CheckCircle2 size={14}/> Financial trend forecast</span>}{scenario && <span><CheckCircle2 size={14}/> What-if scenario and events</span>}</div><button className="primary compact" onClick={downloadReport} disabled={!!busy}><FileSpreadsheet size={15}/> Generate PDF report</button></div> : <EmptyPrompt title="No report yet" text="Run an overview, anomaly investigation, forecast, or what-if simulation. Only completed analyses will be included in your PDF." action="Analyze dataset" onClick={loadOverview}/>}</div>}
       </>}
    </main></div>;
}

function Metric({icon:Icon,label,value}) { return <article className="metric-card">{Icon&&<span className="metric-icon"><Icon size={17}/></span>}<small>{label}</small><strong>{value}</strong></article>; }
function EmptyPrompt({title,text,action,onClick}) { return <div className="empty-prompt"><Sparkles size={23}/><h3>{title}</h3><p>{text}</p><button className="primary compact" onClick={onClick}>{action}</button></div>; }

export default App;
