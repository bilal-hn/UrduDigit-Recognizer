import { useId, useState } from 'react';
import type { ReactNode } from 'react';
import type { EvaluationReport, Membership, ModelData, ModelFeature, Prediction } from './types';
import './diagnostics.css';

type Tab = 'memberships' | 'rules' | 'performance';
type RuleSort = 'id' | 'strength' | 'output' | 'contribution';
type Point = { x: number; y: number };
type Series = { name: string; points: Point[]; color: string; dash?: string };
type Axis = { domain: [number, number]; ticks: number[]; format: (value: number) => string; label: string };

const PALETTE = ['#16765f', '#a05a12', '#4e59a2'];
const DASHES = [undefined, '8 5', '2 4'];
const COUNTS = new Intl.NumberFormat('en-US');
const count = (value: number) => COUNTS.format(value);
const percent = (value: number | null, digits = 1) => value === null ? '—' : `${(value * 100).toFixed(digits)}%`;
const decimal = (value: number, digits = 4) => value.toFixed(digits);
const unitTicks = [0, 0.25, 0.5, 0.75, 1];
const unitFraction = (value: number) => value.toFixed(2).replace(/0+$/, '').replace(/\.$/, '');
const unitAxis = (label: string): Axis => ({ domain: [0, 1], ticks: unitTicks, format: unitFraction, label });

function featureLabel(name: string) {
  const labels: Record<string, string> = {
    'top-1 prob': 'Top-1 probability', top1: 'Top-1 probability',
    margin: 'Confidence margin', entropy: 'Normalized entropy', ink: 'Ink coverage',
  };
  return labels[name.toLowerCase()] ?? name;
}

function membershipLabel(label: string) {
  return label.charAt(0).toUpperCase() + label.slice(1).toLowerCase();
}

function formatRuleValue(value: number) {
  return value !== 0 && Math.abs(value) < 0.0001 ? value.toExponential(2) : decimal(value);
}

function Plot({ series, xAxis, yAxis, title, marker, points = false, compact = false }: {
  series: Series[];
  xAxis: Axis;
  yAxis: Axis;
  title: string;
  marker?: { x: number; values: { y: number; color: string }[] };
  points?: boolean;
  compact?: boolean;
}) {
  const id = useId();
  const width = 520;
  const height = compact ? 176 : 214;
  const left = 64;
  const right = width - 15;
  const top = 28;
  const bottom = height - 45;
  const toX = (x: number) => left + (x - xAxis.domain[0]) * (right - left) / (xAxis.domain[1] - xAxis.domain[0]);
  const toY = (y: number) => bottom - (y - yAxis.domain[0]) * (bottom - top) / (yAxis.domain[1] - yAxis.domain[0]);
  return (
    <svg className="diagnostics-plot" viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby={`${id}-title ${id}-description`}>
      <title id={`${id}-title`}>{title}</title>
      <desc id={`${id}-description`}>{`${yAxis.label} by ${xAxis.label.toLowerCase()}. ${series.map((item) => item.name).join(', ')}.${marker ? ` Selected ${xAxis.label.toLowerCase()} ${xAxis.format(marker.x)}.` : ''}`}</desc>
      <text x={left} y="14" className="diagnostics-axis-title">{yAxis.label}</text>
      {yAxis.ticks.map((tick) => (
        <g key={tick}>
          <line x1={left} x2={right} y1={toY(tick)} y2={toY(tick)} className="diagnostics-gridline" />
          <text x={left - 8} y={toY(tick)} textAnchor="end" dominantBaseline="middle">{yAxis.format(tick)}</text>
        </g>
      ))}
      {xAxis.ticks.map((tick, index) => (
        <text key={tick} x={toX(tick)} y={bottom + 17} textAnchor={index === xAxis.ticks.length - 1 ? 'end' : 'middle'}>{xAxis.format(tick)}</text>
      ))}
      <text x={(left + right) / 2} y={height - 5} textAnchor="middle" className="diagnostics-axis-title">{xAxis.label}</text>
      {marker && <line x1={toX(marker.x)} x2={toX(marker.x)} y1={top} y2={bottom} className="diagnostics-marker" />}
      {series.map((item) => (
        <g key={item.name}>
          <polyline fill="none" stroke={item.color} strokeWidth="2.4" vectorEffect="non-scaling-stroke" strokeLinecap="round" strokeLinejoin="round" strokeDasharray={item.dash} points={item.points.map(({ x, y }) => `${toX(x)},${toY(y)}`).join(' ')} />
          {points && item.points.map(({ x, y }) => <circle key={x} cx={toX(x)} cy={toY(y)} r="3.5" fill={item.color}><title>{`${xAxis.label} ${xAxis.format(x)}, ${yAxis.label} ${yAxis.format(y)}`}</title></circle>)}
        </g>
      ))}
      {marker?.values.map(({ y, color }) => <circle key={color} cx={toX(marker.x)} cy={toY(y)} r="4.5" fill="#fff" stroke={color} strokeWidth="2.4" />)}
    </svg>
  );
}

function SectionHeading({ title, description }: { title: string; description?: string }) {
  return <header className="diagnostics-heading"><h2>{title}</h2>{description && <p>{description}</p>}</header>;
}

function Card({ title, description, children }: { title: string; description?: string; children: ReactNode }) {
  return <section className="diagnostics-card"><h3>{title}</h3>{description && <p className="diagnostics-caption">{description}</p>}{children}</section>;
}

function Empty({ children }: { children: ReactNode }) {
  return <p className="diagnostics-empty">{children}</p>;
}

export function gaussianMembership(input: number, center: number, sigma: number) {
  return Math.exp(-((input - center) ** 2) / (2 * sigma ** 2));
}

function MembershipCard({ feature, input }: { feature: ModelFeature; input?: Prediction['features'][number] }) {
  const [selected, setSelected] = useState<number | 'all'>('all');
  const title = featureLabel(feature.name);
  const visible = feature.memberships.filter((membership) => selected === 'all' || selected === membership.id);
  const styleFor = (membership: Membership) => {
    const index = feature.memberships.indexOf(membership);
    return { color: PALETTE[index], dash: DASHES[index] };
  };
  const membershipValue = (membership: Membership) => input?.memberships.find((item) => item.id === membership.id)?.value;
  const series = visible.map((membership) => ({
    name: membershipLabel(membership.label),
    ...styleFor(membership),
    points: Array.from({ length: 101 }, (_, index) => {
      const x = index / 100;
      return { x, y: gaussianMembership(x, membership.center, membership.sigma) };
    }),
  }));
  const marker = input && {
    x: input.scaled,
    values: visible.flatMap((membership) => {
      const y = membershipValue(membership);
      return y === undefined ? [] : [{ y, color: styleFor(membership).color }];
    }),
  };

  return (
    <Card title={title}>
      <dl className="diagnostics-inline-values">
        <div><dt>Raw</dt><dd>{input ? decimal(input.raw) : '—'}</dd></div>
        <div><dt>Scaled</dt><dd>{input ? decimal(input.scaled) : '—'}</dd></div>
      </dl>
      <div className="diagnostics-toggle" role="group" aria-label={`${title} curves`}>
        <button type="button" aria-pressed={selected === 'all'} onClick={() => setSelected('all')}>Combined</button>
        {feature.memberships.map((membership) => (
          <button key={membership.id} type="button" aria-pressed={selected === membership.id} onClick={() => setSelected(membership.id)}>
            {membershipLabel(membership.label)}
          </button>
        ))}
      </div>
      <Plot compact series={series} xAxis={unitAxis('Scaled input')} yAxis={unitAxis('Membership degree')} title={`${title} membership curves`} marker={marker} />
      <table className="diagnostics-table diagnostics-membership-table" aria-label={`${title} learned parameters and current memberships`}>
        <thead><tr><th scope="col">Membership</th><th scope="col">Center</th><th scope="col">Width σ</th><th scope="col">Degree</th></tr></thead>
        <tbody>{visible.map((membership) => {
          const value = membershipValue(membership);
          return (
            <tr key={membership.id}>
              <th scope="row"><span className="diagnostics-swatch" style={{ color: styleFor(membership).color, borderTopStyle: styleFor(membership).dash ? 'dashed' : 'solid' }} />{membershipLabel(membership.label)}</th>
              <td>{decimal(membership.center)}</td><td>{decimal(membership.sigma)}</td><td>{value === undefined ? '—' : decimal(value)}</td>
            </tr>
          );
        })}</tbody>
      </table>
    </Card>
  );
}

function Memberships({ model, prediction }: { model: ModelData | null; prediction: Prediction | null }) {
  return (
    <section className="diagnostics-section">
      <SectionHeading title="Membership functions" description="Four inputs feed the ANFIS gate. Each curve shows the learned degree of membership across scaled inputs from 0 to 1." />
      {model?.anfis ? (
        <>
          {!prediction && <p className="diagnostics-caption">Analyze an image to mark its scaled input on each chart and see its membership degrees.</p>}
          <div className="diagnostics-grid">
            {model.anfis.features.map((feature) => <MembershipCard key={feature.name} feature={feature} input={prediction?.features.find((item) => item.name === feature.name)} />)}
          </div>
        </>
      ) : <Empty>Membership curves are available when the ANFIS checkpoint loads.</Empty>}
    </section>
  );
}

const ruleColumns: { key: RuleSort; label: string }[] = [
  { key: 'id', label: 'Rule' },
  { key: 'strength', label: 'Firing strength' },
  { key: 'output', label: 'Raw output' },
  { key: 'contribution', label: 'Weighted contribution' },
];

function RuleExplorer({ model, prediction }: { model: ModelData | null; prediction: Prediction }) {
  const [sort, setSort] = useState<{ key: RuleSort; descending: boolean }>({ key: 'strength', descending: true });
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const strongest = [...prediction.rules].sort((a, b) => b.strength - a.strength || a.id - b.id);
  const sorted = [...prediction.rules].sort((a, b) => (a[sort.key] - b[sort.key]) * (sort.descending ? -1 : 1) || a.id - b.id);
  const chosen = prediction.rules.find((rule) => rule.id === selectedId) ?? strongest[0];
  const total = prediction.rules.reduce((sum, rule) => sum + rule.contribution, 0);
  const detailId = useId();
  function changeSort(key: RuleSort) {
    setSort((current) => ({ key, descending: current.key === key ? !current.descending : key !== 'id' }));
  }

  return (
    <>
      <Card title="Strongest rules" description="Rules are ranked by normalized firing strength for this image.">
        <div className="diagnostics-strongest">
          {strongest.slice(0, 3).map((rule) => (
            <div className="diagnostics-rule-summary" key={rule.id}>
              <div className="diagnostics-rule-line"><strong>Rule {rule.id}</strong><span>{percent(rule.strength, 2)} strength</span></div>
              <p>{rule.text}</p>
              <dl className="diagnostics-inline-values"><div><dt>Raw output</dt><dd>{formatRuleValue(rule.output)}</dd></div><div><dt>Contribution</dt><dd>{formatRuleValue(rule.contribution)}</dd></div></dl>
            </div>
          ))}
        </div>
        <dl className="diagnostics-inline-values diagnostics-rule-totals">
          <div><dt>Sum of contributions</dt><dd>{decimal(total, 6)}</dd></div>
          <div><dt>Unclipped gate score</dt><dd>{decimal(prediction.gate_score, 6)}</dd></div>
          <div><dt>Estimated error</dt><dd>{percent(prediction.p_wrong, 2)}</dd></div>
        </dl>
      </Card>
      <Card title={`All ${prediction.rules.length} rules`} description="Sort by any numeric column or select a rule to inspect its four membership degrees.">
        {chosen && (
          <section id={detailId} className="diagnostics-rule-detail" aria-live="polite" aria-label="Selected rule details">
            <h4>Rule {chosen.id}</h4>
            <p>{chosen.text}</p>
            <dl className="diagnostics-inline-values">
              <div><dt>Normalized strength</dt><dd>{percent(chosen.strength, 4)}</dd></div>
              <div><dt>Raw output</dt><dd>{formatRuleValue(chosen.output)}</dd></div>
              <div><dt>Weighted contribution</dt><dd>{formatRuleValue(chosen.contribution)}</dd></div>
            </dl>
            <dl className="diagnostics-rule-degrees">
              {chosen.membership_ids.map((id, index) => {
                const feature = prediction.features[index];
                if (!feature) return null;
                const membership = model?.anfis?.features.find((item) => item.name === feature.name)?.memberships.find((item) => item.id === id);
                const value = feature.memberships.find((item) => item.id === id)?.value;
                return <div key={feature.name}><dt>{featureLabel(feature.name)}</dt><dd>{membership && `${membershipLabel(membership.label)} · `}{value === undefined ? '—' : decimal(value)}</dd></div>;
              })}
            </dl>
          </section>
        )}
        <div className="diagnostics-scroll diagnostics-rule-scroll" tabIndex={0} role="region" aria-label="Scrollable list of ANFIS rules">
          <table className="diagnostics-table diagnostics-rules-table">
            <thead><tr>
              <th scope="col" aria-sort={sort.key === 'id' ? sort.descending ? 'descending' : 'ascending' : undefined}>
                <button type="button" onClick={() => changeSort('id')}>Rule <span aria-hidden="true">{sort.key === 'id' ? sort.descending ? '↓' : '↑' : '↕'}</span></button>
              </th>
              <th scope="col">Conditions</th>
              {ruleColumns.slice(1).map(({ key, label }) => (
                <th key={key} scope="col" aria-sort={sort.key === key ? sort.descending ? 'descending' : 'ascending' : undefined}>
                  <button type="button" onClick={() => changeSort(key)}>{label} <span aria-hidden="true">{sort.key === key ? sort.descending ? '↓' : '↑' : '↕'}</span></button>
                </th>
              ))}
            </tr></thead>
            <tbody>{sorted.map((rule) => (
              <tr key={rule.id} data-selected={chosen?.id === rule.id || undefined}>
                <th scope="row"><button className="diagnostics-rule-button" type="button" aria-pressed={chosen?.id === rule.id} aria-controls={detailId} onClick={() => setSelectedId(rule.id)}>Rule {rule.id}</button></th>
                <td>{rule.text}</td><td>{percent(rule.strength, 4)}</td><td>{formatRuleValue(rule.output)}</td><td>{formatRuleValue(rule.contribution)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </Card>
    </>
  );
}

function Rules({ model, prediction }: { model: ModelData | null; prediction: Prediction | null }) {
  return (
    <section className="diagnostics-section">
      <SectionHeading title="Fuzzy rules" description="Each rule pairs one membership from each input. Its firing strength weights its raw output in the ANFIS score." />
      {prediction?.rules.length ? <RuleExplorer key={prediction.id} model={model} prediction={prediction} /> : <Empty>Analyze an image to inspect {model?.anfis?.rule_count ?? 81} rule strengths and their contributions.</Empty>}
    </section>
  );
}

function linearAxis(label: string, min: number, max: number, format: Axis['format'], intervals = 4): Axis {
  const limit = max > min ? max : min + 1;
  return { label, domain: [min, limit], format, ticks: Array.from({ length: intervals + 1 }, (_, index) => min + (limit - min) * index / intervals) };
}

function epochAxis(epochs: number[]): Axis {
  const first = epochs[0] ?? 1;
  const last = epochs.at(-1) ?? first;
  const ticks = epochs.length <= 6 ? epochs : Array.from({ length: 5 }, (_, index) => Math.round(first + (last - first) * index / 4));
  return { label: 'Epoch', domain: [first, Math.max(first + 1, last)], ticks, format: (value) => String(value) };
}

function phaseLabel(phase: string) {
  if (phase === 'pretrain') return 'Pretraining';
  if (phase === 'final') return 'Final fit';
  if (phase.startsWith('fold_')) return `Development fold ${phase.slice(5)}`;
  return phase.replaceAll('_', ' ');
}

function CnnTraining({ history }: { history: NonNullable<ModelData['training']['cnn']> }) {
  const phases = Object.keys(history.phases);
  const [selected, setSelected] = useState(phases.includes('final') ? 'final' : phases[0] ?? '');
  const phase = history.phases[selected];
  const epochs = phase?.epochs ?? [];
  const xAxis = epochAxis(epochs.map(({ epoch }) => epoch));
  const lossMax = Math.max(0.1, Math.ceil(Math.max(...epochs.map(({ loss }) => loss)) * 10) / 10);
  const accuracyMin = Math.max(0, Math.min(0.95, Math.floor(Math.min(...epochs.map(({ accuracy }) => accuracy)) * 20) / 20));

  return (
    <Card title="CNN training" description="Training loss and accuracy by epoch for each fitted phase.">
        {phases.length ? (
          <>
            <label className="diagnostics-select">Training phase <select value={selected} onChange={(event) => setSelected(event.target.value)}>{phases.map((key) => <option key={key} value={key}>{phaseLabel(key)}</option>)}</select></label>
            {epochs.length ? (
              <>
                <div className="diagnostics-grid diagnostics-training-plots">
                  <div><h4>Training loss</h4><Plot compact points title={`${phaseLabel(selected)} training loss`} series={[{ name: 'Training loss', color: PALETTE[0], points: epochs.map(({ epoch, loss }) => ({ x: epoch, y: loss })) }]} xAxis={xAxis} yAxis={linearAxis('Training loss', 0, lossMax, (value) => decimal(value, 2))} /></div>
                  <div><h4>Training accuracy</h4><Plot compact points title={`${phaseLabel(selected)} training accuracy`} series={[{ name: 'Training accuracy', color: PALETTE[2], points: epochs.map(({ epoch, accuracy }) => ({ x: epoch, y: accuracy })) }]} xAxis={xAxis} yAxis={linearAxis('Training accuracy', accuracyMin, 1, (value) => percent(value, 0))} /></div>
                </div>
                <details className="diagnostics-details">
                  <summary>Epoch values</summary>
                  <div className="diagnostics-scroll">
                    <table className="diagnostics-table" aria-label={`${phaseLabel(selected)} epoch metrics`}>
                      <thead><tr><th scope="col">Epoch</th><th scope="col">Loss</th><th scope="col">Training accuracy</th><th scope="col">Learning rate</th><th scope="col">Duration</th></tr></thead>
                      <tbody>{epochs.map((epoch) => <tr key={epoch.epoch}><th scope="row">{epoch.epoch}</th><td>{decimal(epoch.loss)}</td><td>{percent(epoch.accuracy, 2)}</td><td>{epoch.learning_rate}</td><td>{decimal(epoch.elapsed_seconds, 1)} s</td></tr>)}</tbody>
                    </table>
                  </div>
                </details>
              </>
            ) : <Empty>Epoch metrics are missing for this phase.</Empty>}
          </>
        ) : <Empty>CNN training phases are missing from the history.</Empty>}
    </Card>
  );
}

function DevelopmentFolds({ history }: { history: ModelData['training']['cnn'] }) {
  const folds = Object.entries(history?.phases ?? {}).flatMap(([key, phase]) => {
    const accuracy = phase.held_out_accuracy;
    return typeof accuracy === 'number' ? [{ label: phaseLabel(key), accuracy }] : [];
  });
  return (
    <Card title="Held-out development accuracy" description="Each development fold was scored on its held-out samples.">
      {folds.length ? <ul className="diagnostics-bars">{folds.map(({ label, accuracy }) => <li key={label} className="diagnostics-bar-row"><span>{label}</span><span className="diagnostics-bar-track" aria-hidden="true"><span style={{ width: `${accuracy * 100}%` }} /></span><strong>{percent(accuracy, 2)}</strong></li>)}</ul> : <Empty>Held-out fold accuracy is missing from the CNN history.</Empty>}
    </Card>
  );
}

function CnnArchitecture({ cnn }: { cnn: NonNullable<ModelData['cnn']> }) {
  return (
    <Card title="CNN architecture">
      <p className="diagnostics-parameter-total"><strong>{count(cnn.parameters)}</strong> trainable parameters</p>
      <div className="diagnostics-scroll">
        <table className="diagnostics-table diagnostics-architecture" aria-label="CNN architecture by stage">
          <thead><tr><th scope="col">Stage</th><th scope="col">Output shape</th><th scope="col">Parameters</th></tr></thead>
          <tbody>{cnn.architecture.map((layer) => <tr key={`${layer.name}-${layer.output}`}><th scope="row">{layer.name}</th><td>{layer.output}</td><td>{count(layer.parameters)}</td></tr>)}</tbody>
        </table>
      </div>
    </Card>
  );
}

function AnfisTraining({ history }: { history: NonNullable<ModelData['training']['gate']> }) {
  const first = history.mse[0];
  const last = history.mse.at(-1);
  const epochs = history.mse.map((_, index) => index + 1);
  const mseMin = Math.floor(Math.min(...history.mse) * 10_000) / 10_000;
  const mseMax = Math.ceil(Math.max(...history.mse) * 10_000) / 10_000;
  return (
    <Card title="ANFIS training" description="Mean squared error on out-of-fold CNN predictions.">
      {first !== undefined && last !== undefined ? (
        <>
          <dl className="diagnostics-inline-values">
            <div><dt>Initial MSE</dt><dd>{decimal(first, 6)}</dd></div><div><dt>Final MSE</dt><dd>{decimal(last, 6)}</dd></div>
            <div><dt>Development predictions</dt><dd>{count(history.out_of_fold_samples)}</dd></div><div><dt>CNN errors</dt><dd>{count(history.out_of_fold_errors)}</dd></div>
          </dl>
          <Plot points={epochs.length === 1} title="ANFIS training mean squared error by epoch" xAxis={epochAxis(epochs)} yAxis={linearAxis('Mean squared error', mseMin, mseMax > mseMin ? mseMax : mseMin + 0.0001, (value) => decimal(value, 5))} series={[{ name: 'Mean squared error', color: PALETTE[0], points: history.mse.map((y, index) => ({ x: index + 1, y })) }]} />
        </>
      ) : <Empty>Mean squared error is missing from the ANFIS history.</Empty>}
    </Card>
  );
}

function datasetLabel(key: string) {
  const labels: Record<string, string> = { test: 'Kaggle Urdu digits', test_uhat: 'UHAT', hoda_test: 'Hoda', kaggle_originals: 'Kaggle originals', urdu_combined: 'Urdu combined' };
  return labels[key] ?? key.replaceAll('_', ' ');
}

function negativeLabel(key: string) {
  const labels: Record<string, string> = { all: 'All non-digits', 'digit+strokes': 'Digits with extra strokes', generated: 'Generated marks', letter: 'Letters' };
  return labels[key] ?? key.replaceAll('_', ' ');
}

function ConfusionMatrix({ matrix, labels }: { matrix: number[][]; labels: ModelData['labels'] }) {
  if (!Array.isArray(matrix) || !matrix.length) return <Empty>The confusion matrix is missing from the evaluation report.</Empty>;
  const columns = Array.from({ length: matrix[0].length }, (_, index) => labels.find((item) => item.id === index)?.label ?? String(index));
  const labelAt = (index: number) => index === 10 ? 'Not a digit' : `${index} (${columns[index]})`;
  return (
    <>
      <p className="diagnostics-caption">Rows show the actual digit. Columns show the CNN prediction. Darker cells account for more of their row.</p>
      <div className="diagnostics-scroll" tabIndex={0} role="region" aria-label="Scrollable confusion matrix">
        <table className="diagnostics-matrix" aria-label="Urdu CNN confusion matrix">
          <thead><tr><th scope="col">Actual ↓ / Predicted →</th>{columns.map((label, index) => <th key={index} scope="col" aria-label={labelAt(index)}>{index === 10 ? 'Non-digit' : label}</th>)}</tr></thead>
          <tbody>{matrix.map((row, actual) => {
            const total = row.reduce((sum, value) => sum + value, 0);
            return <tr key={actual}><th scope="row" aria-label={labelAt(actual)}>{columns[actual]}</th>{row.map((value, predicted) => {
              const fraction = total ? value / total : 0;
              return <td key={predicted} title={`Actual ${labelAt(actual)}, predicted ${labelAt(predicted)}, ${count(value)} images`} style={{ backgroundColor: `rgba(28, 103, 76, ${value ? 0.12 + 0.87 * fraction : 0.025})`, color: fraction > 0.61 ? '#fff' : undefined }}>{count(value)}</td>;
            })}</tr>;
          })}</tbody>
        </table>
      </div>
    </>
  );
}

function ReviewCurve({ curves }: { curves?: EvaluationReport['review_curves'] }) {
  if (!curves || !Array.isArray(curves.coverage) || !curves.coverage.length || [curves.anfis_accuracy, curves.confidence_accuracy, curves.review_rate].some((values) => !Array.isArray(values) || values.length !== curves.coverage.length)) {
    return <Empty>Review budget metrics are unavailable for this evaluation.</Empty>;
  }
  return <ReviewCurveChart curves={curves} />;
}

function ReviewCurveChart({ curves }: { curves: EvaluationReport['review_curves'] }) {
  const { anfis_accuracy, confidence_accuracy, coverage, review_rate } = curves;
  const rateIndex = review_rate.findIndex((rate) => rate >= 0.10);
  const [index, setIndex] = useState(rateIndex < 0 ? 0 : rateIndex);
  const start = Math.max(0, Math.floor(Math.min(...coverage) * 10) / 10);
  const minAccuracy = Math.max(0, Math.min(0.99, Math.floor(Math.min(...anfis_accuracy, ...confidence_accuracy) * 100) / 100));
  const selected = [anfis_accuracy[index], confidence_accuracy[index]];
  const curvesByName = [
    { name: 'ANFIS ranking', values: anfis_accuracy },
    { name: 'CNN confidence ranking', values: confidence_accuracy },
  ];
  return (
    <>
      <div className="diagnostics-legend">{curvesByName.map((item, position) => <span key={item.name}><span className="diagnostics-swatch" style={{ color: PALETTE[position], borderTopStyle: position ? 'dashed' : 'solid' }} />{item.name}</span>)}</div>
      <Plot title="Accepted accuracy at matched review budgets" xAxis={linearAxis('Coverage of held-out Urdu digits', start, 1, (value) => percent(value, 0), 5)} yAxis={linearAxis('Accepted accuracy', minAccuracy, 1, (value) => percent(value, 1), 3)} series={curvesByName.map((item, position) => ({ name: item.name, points: coverage.map((x, i) => ({ x, y: item.values[i] })), color: PALETTE[position], dash: DASHES[position] }))} marker={{ x: coverage[index], values: selected.map((y, position) => ({ y, color: PALETTE[position] })) }} />
      <label className="diagnostics-budget">
        <span>Review budget <strong>{percent(review_rate[index], 2)}</strong></span>
        <input type="range" min="0" max={coverage.length - 1} step="1" value={index} aria-valuetext={`${percent(review_rate[index], 2)} reviewed, ${percent(coverage[index], 2)} coverage`} onChange={(event) => setIndex(event.target.valueAsNumber)} />
      </label>
      <dl className="diagnostics-inline-values diagnostics-budget-values">
        <div><dt>Coverage</dt><dd>{percent(coverage[index], 2)}</dd></div><div><dt>ANFIS accepted accuracy</dt><dd>{percent(selected[0], 2)}</dd></div><div><dt>CNN confidence accepted accuracy</dt><dd>{percent(selected[1], 2)}</dd></div>
      </dl>
    </>
  );
}

function GateBreakdown({ gate }: { gate: EvaluationReport['urdu_gate'] }) {
  const outcomes = [
    { label: 'Accepted', value: gate.accepted, color: '#267656' },
    { label: 'Sent to review', value: gate.referred, color: '#c98127' },
    { label: 'Classified non-digit', value: gate.cnn_non_digit, color: '#80545e' },
  ];
  return (
    <>
      <p className="diagnostics-parameter-total"><strong>{percent(gate.accepted_accuracy, 2)}</strong> accepted accuracy</p>
      <div className="diagnostics-outcome-track" aria-hidden="true">{outcomes.map(({ label, value, color }) => <span key={label} style={{ width: `${gate.n ? 100 * value / gate.n : 0}%`, backgroundColor: color }} />)}</div>
      <dl className="diagnostics-outcomes">{outcomes.map(({ label, value, color }) => <div key={label}><dt><span style={{ backgroundColor: color }} />{label}</dt><dd>{count(value)} <small>({percent(gate.n ? value / gate.n : null)})</small></dd></div>)}</dl>
      <p className="diagnostics-caption">{count(gate.accepted_correct)} correct among {count(gate.accepted)} accepted images from {count(gate.n)} held-out Urdu digits.</p>
    </>
  );
}

function Evaluation({ evaluation, labels }: { evaluation: ModelData['evaluation']; labels: ModelData['labels'] }) {
  const { status, report } = evaluation;
  const stateMessage = {
    missing: 'There is no saved held-out evaluation report for this run.',
    mismatched: 'The evaluation report refers to different model artifacts.',
    unverified: 'The saved evaluation report could not be validated for this checkpoint bundle.',
    matched: 'The held-out evaluation report is unavailable.',
  };
  return (
    <section className="diagnostics-section">
      <SectionHeading title="Held-out evaluation" description={status === 'matched' && report ? `The saved evaluation matches the loaded checkpoint bundle. ANFIS review cutoff ${percent(report.threshold, 2)}.` : undefined} />
      {status === 'matched' && report ? (
        <>
          <div className="diagnostics-grid">
            <Card title="CNN accuracy by dataset">
              <div className="diagnostics-scroll">
                <table className="diagnostics-table" aria-label="Held-out CNN accuracy by dataset"><thead><tr><th scope="col">Dataset</th><th scope="col">Correct</th><th scope="col">Samples</th><th scope="col">Accuracy</th></tr></thead>
                  <tbody>{Object.entries(report.datasets).map(([name, item]) => <tr key={name}><th scope="row">{datasetLabel(name)}</th><td>{count(item.cnn_correct)}</td><td>{count(item.n)}</td><td>{percent(item.cnn_accuracy, 2)}</td></tr>)}</tbody>
                </table>
              </div>
            </Card>
            <Card title="Urdu gate decisions"><GateBreakdown gate={report.urdu_gate} /></Card>
          </div>
          <Card title="Urdu confusion matrix"><ConfusionMatrix matrix={report.confusion_matrix} labels={labels} /></Card>
          <div className="diagnostics-grid">
            <Card title="Non-digit outcomes" description="A false accept occurs when the pipeline accepts a non-digit as a digit.">
              <div className="diagnostics-scroll" tabIndex={0} role="region" aria-label="Scrollable non-digit outcomes table">
                <table className="diagnostics-table diagnostics-negatives" aria-label="Non-digit outcomes by group"><thead><tr><th scope="col">Group</th><th scope="col">Samples</th><th scope="col">Accepted</th><th scope="col">Reviewed</th><th scope="col">CNN non-digit</th><th scope="col">False accepts</th></tr></thead>
                  <tbody>{Object.entries(report.non_digits).map(([name, item]) => <tr key={name}><th scope="row">{negativeLabel(name)}</th><td>{count(item.n)}</td><td>{count(item.accepted)}</td><td>{count(item.referred)}</td><td>{count(item.cnn_non_digit)}</td><td>{percent(item.false_accept_rate, 2)}</td></tr>)}</tbody>
                </table>
              </div>
            </Card>
            <Card title="Review and coverage" description="Accepted accuracy for the two rankings at the same review budgets."><ReviewCurve curves={report.review_curves} /></Card>
          </div>
        </>
      ) : <Empty>{stateMessage[status]}</Empty>}
    </section>
  );
}

function Performance({ model }: { model: ModelData | null }) {
  const history = model?.training.cnn;
  const gate = model?.training.gate;
  return (
    <section className="diagnostics-section">
      <SectionHeading title="Model performance" description="Inspect the CNN architecture, the saved training histories and held-out evaluation." />
      {!model ? <Empty>Model diagnostics have yet to load.</Empty> : (
        <>
          <div className="diagnostics-grid">
            {model.cnn ? <CnnArchitecture cnn={model.cnn} /> : <Card title="CNN architecture"><Empty>The CNN checkpoint has yet to load.</Empty></Card>}
            <DevelopmentFolds history={history ?? null} />
          </div>
          {history?.phases ? <CnnTraining history={history} /> : <Card title="CNN training"><Empty>CNN training history is unavailable for this artifact bundle.</Empty></Card>}
          {gate && Array.isArray(gate.mse) ? <AnfisTraining history={gate} /> : <Card title="ANFIS training"><Empty>ANFIS training history is unavailable for this artifact bundle.</Empty></Card>}
          <Evaluation evaluation={model.evaluation} labels={model.labels} />
        </>
      )}
    </section>
  );
}

export function Diagnostics({ model, prediction, tab }: { model: ModelData | null; prediction: Prediction | null; tab: Tab }) {
  if (tab === 'memberships') return <Memberships model={model} prediction={prediction} />;
  if (tab === 'rules') return <Rules model={model} prediction={prediction} />;
  return <Performance model={model} />;
}
