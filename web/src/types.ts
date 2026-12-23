export type Decision = 'accept' | 'review' | 'reject'
export type Label = { id: number; label: string }
export type FeedbackSummary = {
  total: number
  decisions: { decision: Decision; count: number; correct: number }[]
}
export type FeedbackResult = { label: number; correct: boolean; message: string; feedback: FeedbackSummary }
export type Membership = { id: number; label: string; center: number; sigma: number }
export type ModelFeature = { name: string; memberships: Membership[] }
export type Rule = {
  id: number
  text: string
  membership_ids: number[]
  strength: number
  output: number
  contribution: number
}
export type Prediction = {
  id: string
  decision: Decision
  cnn_guess: number
  confidence: number
  scores: number[]
  p_wrong: number
  threshold: number
  gate_score: number
  processed_image: string
  features: { name: string; raw: number; scaled: number; memberships: { id: number; value: number }[] }[]
  rules: Rule[]
}
export type Epoch = { epoch: number; loss: number; accuracy: number; learning_rate: number; elapsed_seconds: number }
export type CnnHistory = {
  phases: Record<string, { epochs: Epoch[]; held_out_accuracy?: number }>
  device_name?: string | null
  seed?: number
  n_folds?: number
}
export type GateHistory = { mse: number[]; out_of_fold_samples: number; out_of_fold_errors: number; threshold: number; device: string }
export type DecisionCounts = { n: number; accepted: number; referred: number; cnn_non_digit: number }
export type EvaluationReport = {
  device: string
  gate_device: string
  threshold: number
  datasets: Record<string, { n: number; cnn_correct: number; cnn_accuracy: number | null }>
  urdu_gate: DecisionCounts & { accepted_correct: number; accepted_accuracy: number | null; acceptance_rate: number | null; referral_rate: number | null }
  non_digits: Record<string, DecisionCounts & { false_accept_rate: number | null }>
  confusion_matrix: number[][]
  review_curves: { review_rate: number[]; coverage: number[]; anfis_accuracy: number[]; confidence_accuracy: number[] }
  provenance?: { evaluation_gpu?: string }
}
export type ModelData = {
  ready: boolean
  error: string | null
  labels: Label[]
  cnn: { parameters: number; architecture: { name: string; output: string; parameters: number }[] } | null
  anfis: { threshold: number; features: ModelFeature[]; rule_count: number } | null
  training: { cnn: CnnHistory | null; gate: GateHistory | null; manifest: { gpu?: string; seed?: number } | null }
  evaluation: { status: 'matched' | 'missing' | 'mismatched' | 'unverified'; report: EvaluationReport | null }
  feedback: FeedbackSummary
}

export const digits = ['۰', '۱', '۲', '۳', '۴', '۵', '۶', '۷', '۸', '۹']
export const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`
