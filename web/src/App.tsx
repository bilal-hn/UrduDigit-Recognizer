import { useEffect, useRef, useState } from 'react'
import {
  Activity, ArrowDown, BarChart3, Check, ChevronRight, CircleAlert, GitBranch,
  Layers3, ScanLine, ScanText, Waves,
} from 'lucide-react'
import { Diagnostics } from './Diagnostics'
import { Sketchpad } from './Sketchpad'
import { digits, percent } from './types'
import type { Decision, FeedbackResult, ModelData, Prediction } from './types'

const decisions: Record<Decision, { title: string; label: string; description: string }> = {
  accept: { title: 'Digit recognized', label: 'Accepted', description: 'The prediction passed the ANFIS review threshold.' },
  review: { title: 'Human review needed', label: 'Needs review', description: 'Check the CNN’s best guess and select the correct label.' },
  reject: { title: 'Not a digit', label: 'Rejected', description: 'The CNN selected its non-digit class.' },
}

const tabs = [
  { id: 'memberships', title: 'Membership functions', Icon: Waves },
  { id: 'rules', title: 'Fuzzy rules', Icon: GitBranch },
  { id: 'performance', title: 'Model performance', Icon: BarChart3 },
] as const

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  const data = await response.json().catch(() => null)
  if (!response.ok || !data) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'The model service could not complete this request.')
  }
  return data as T
}

export function App() {
  const [model, setModel] = useState<ModelData | null>(null)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [feedback, setFeedback] = useState<FeedbackResult | null>(null)
  const [tab, setTab] = useState<(typeof tabs)[number]['id']>('memberships')
  const [mode, setMode] = useState<'draw' | 'upload'>('draw')
  const [hasDrawing, setHasDrawing] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const [savingLabel, setSavingLabel] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [feedbackError, setFeedbackError] = useState('')
  const [modelError, setModelError] = useState('')
  const canvas = useRef<HTMLCanvasElement>(null)
  const hasInput = mode === 'draw' ? hasDrawing : Boolean(file)

  function loadModel(signal?: AbortSignal) {
    setModelError('')
    request<ModelData>('/api/model', { signal })
      .then(setModel)
      .catch(() => { if (!signal?.aborted) setModelError('Could not connect to the model service.') })
  }

  useEffect(() => {
    const controller = new AbortController()
    loadModel(controller.signal)
    return () => controller.abort()
  }, [])

  function clearResult() {
    setPrediction(null)
    setFeedback(null)
    setError('')
    setFeedbackError('')
  }

  async function predict() {
    if (busy || !hasInput) return
    clearResult()
    setBusy(true)
    try {
      const sample = mode === 'upload' ? file : await new Promise<Blob | null>(resolve => {
        if (!canvas.current) resolve(null)
        else canvas.current.toBlob(resolve, 'image/png')
      })
      if (!sample) throw new Error('Draw or upload a digit first.')
      const body = new FormData()
      body.set('image', sample, sample instanceof File ? sample.name : 'drawing.png')
      setPrediction(await request<Prediction>('/api/predict', { method: 'POST', body }))
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'Prediction failed.')
    } finally {
      setBusy(false)
    }
  }

  async function save(label: number) {
    if (!prediction || feedback || savingLabel !== null) return
    setSavingLabel(label)
    setFeedbackError('')
    try {
      const result = await request<FeedbackResult>('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: prediction.id, label }),
      })
      setFeedback(result)
      setModel(current => current ? { ...current, feedback: result.feedback } : current)
    } catch (failure) {
      setFeedbackError(failure instanceof Error ? failure.message : 'The label could not be saved.')
    } finally {
      setSavingLabel(null)
    }
  }

  const outcome = prediction ? decisions[prediction.decision] : null
  const status = model?.ready ? 'Model ready' : modelError || model ? 'Model unavailable' : 'Connecting to model'
  const locked = busy || savingLabel !== null

  return <>
    <header className="site-header">
      <div className="shell header-inner">
        <a className="brand" href="#top"><span className="brand-mark"><ScanLine size={21} /><b lang="ur">۲</b></span><span>Urdu Digit Studio</span></a>
        <nav aria-label="Primary navigation"><a href="#recognize">Recognizer</a><a href="#explore">Model Explorer</a></nav>
        <span className={'status-chip' + (model?.ready ? ' is-ready' : '')}><i />{status}</span>
      </div>
    </header>

    <main id="top" className="shell">
      <section className="hero" aria-labelledby="hero-title">
        <div className="hero-copy">
          <p className="eyebrow"><span /> Urdu handwriting recognition</p>
          <h1 id="hero-title">Read the digit.<br /><em>See the reasoning.</em></h1>
          <p>Draw or upload a handwritten Urdu digit and explore how the neural network and fuzzy rules reach a decision.</p>
        </div>
        <div className="hero-visual">
          <div className="sample-tile" aria-hidden="true"><ScanLine size={108} strokeWidth={0.7} /><span lang="ur">۲</span></div>
          <ol className="pipeline" aria-label="Recognition pipeline">
            <li><ScanText size={16} /><span>Handwritten input</span></li>
            <li className="pipeline-link"><ArrowDown size={13} /></li>
            <li><Layers3 size={16} /><span>CNN prediction</span></li>
            <li className="pipeline-link"><ArrowDown size={13} /></li>
            <li><GitBranch size={16} /><span>ANFIS decision</span></li>
          </ol>
        </div>
      </section>

      <section id="recognize" className="workspace" aria-label="Digit recognizer">
        <div className="card input-card">
          <h2>Digit input</h2>
          <Sketchpad canvasRef={canvas} disabled={locked}
            onChange={value => { setHasDrawing(value); clearResult() }}
            onFile={value => { setFile(value); clearResult() }}
            onMode={value => { setMode(value); clearResult() }} />
          {(error || modelError || model?.error) && <p className="error" role="alert">{error || modelError || model?.error}</p>}
          {modelError && <button type="button" className="secondary retry" onClick={() => loadModel()}>Retry connection</button>}
          <button type="button" className="primary predict" disabled={!hasInput || locked || !model?.ready} onClick={predict}>
            {busy && <span className="spinner" />} {busy ? 'Reading digit…' : 'Read digit'}
          </button>
        </div>

        <div className="card result-card" aria-busy={busy}>
          <h2>Recognition result</h2>
          {prediction && outcome ? <div className="appear" key={prediction.id}>
            <div className={'verdict verdict-' + prediction.decision} role="status">
              <div className="verdict-symbol">{prediction.cnn_guess === 10 ? <CircleAlert size={36} /> : <span lang="ur">{digits[prediction.cnn_guess]}</span>}</div>
              <div><span className="verdict-label">{outcome.label}</span><h3>{outcome.title}</h3>
                {prediction.cnn_guess !== 10 && <div className="guess">CNN prediction <strong>{prediction.cnn_guess}</strong></div>}
                <p>{outcome.description}</p></div>
            </div>
            <div className="risk">
              <div><span>CNN confidence</span><strong>{percent(prediction.confidence)}</strong></div>
              <div><span>Estimated error</span><strong>{percent(prediction.p_wrong)}</strong></div>
              <div><span>Review threshold</span><strong>{percent(prediction.threshold)}</strong></div>
            </div>
            <div className="feedback">
              <h3>{prediction.decision === 'review' ? 'Choose the correct label' : 'Confirm or correct this result'}</h3>
              {feedback ? <p className="saved" role="status"><Check size={19} />{feedback.message}</p> :
                <div className="label-buttons">{Array.from({ length: 11 }, (_, label) =>
                  <button type="button" key={label} disabled={savingLabel !== null} onClick={() => save(label)}
                    aria-label={label === 10 ? 'Label as not a digit' : 'Label as digit ' + label}>
                    {savingLabel === label ? '…' : label === 10 ? 'Not a digit' : <><span lang="ur">{digits[label]}</span><small>{label}</small></>}
                  </button>)}</div>}
              {feedbackError && <p className="error" role="alert">{feedbackError}</p>}
            </div>
          </div> : <div className="result-empty" role="status">
            <div className="empty-icon">{busy ? <span className="spinner" /> : <ScanLine size={33} strokeWidth={1.5} />}</div>
            <h3>{busy ? 'Reading your digit' : 'Waiting for an input'}</h3>
            <p>{busy ? 'Running the CNN and evaluating the fuzzy rules.' : 'Draw or upload a digit and select Read digit to see the prediction.'}</p>
          </div>}
        </div>
      </section>

      {prediction && <section className="card scores appear" aria-labelledby="scores-title">
        <div>
          <h2 id="scores-title">CNN class probabilities</h2>
          <div className="score-list">
            {prediction.scores.map((score, index) => ({ score, index })).sort((a, b) => b.score - a.score).map(({ score, index }) =>
              <div key={index} className={'score-row' + (index === prediction.cnn_guess ? ' top-score' : '')}>
                <span>{index === 10 ? 'Not a digit' : <><b lang="ur">{digits[index]}</b><small> ({index})</small></>}</span>
                <div className="score-track" aria-hidden="true"><div style={{ width: percent(score, 5) }} /></div>
                <strong>{percent(score, 2)}</strong>
              </div>)}
          </div>
        </div>
        <figure className="processed">
          <img src={prediction.processed_image} alt="Normalized grayscale digit supplied to the CNN" />
          <figcaption>Processed input <span>64 × 64 pixels</span></figcaption>
        </figure>
      </section>}

      <section id="explore" className="explorer" aria-labelledby="explore-title">
        <div className="section-heading"><div><p className="eyebrow"><span /> CNN + ANFIS</p><h2 id="explore-title">Model Explorer</h2></div><Activity size={28} aria-hidden="true" /></div>
        <div className="explorer-nav" aria-label="Model details">
          {tabs.map(({ id, title, Icon }) => <button type="button" aria-pressed={tab === id} key={id} onClick={() => setTab(id)}><Icon size={18} />{title}<ChevronRight size={15} /></button>)}
        </div>
        <Diagnostics tab={tab} model={model} prediction={prediction} />
      </section>

      <details className="card feedback-summary">
        <summary>Local review log <span>{model?.feedback.total ?? 0} labeled</span></summary>
        {model?.feedback.decisions.length ? <div className="log-grid">
          {model.feedback.decisions.map(row => <div key={row.decision}><strong>{decisions[row.decision].label}</strong><span>{row.count} labeled · {row.correct} CNN matches</span></div>)}
        </div> : <p>Saved labels will appear here after a review.</p>}
      </details>
    </main>

    <footer className="site-footer"><div className="shell"><span>Urdu Digit Studio</span><span>CNN classification · ANFIS review</span></div></footer>
  </>
}
