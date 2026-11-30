export type PageName =
  | "Home / Overview"
  | "Intelligence Dashboard"
  | "Neural Engine"
  | "Symbolic Reasoning Engine"
  | "Hybrid Intelligence Engine"
  | "Knowledge Graph"
  | "Decision Explanation"
  | "Experiment Laboratory"
  | "Dataset Management"
  | "Model Evaluation"
  | "API Playground"
  | "System Settings";

export interface DashboardSummary {
  total_experiments: number;
  active_models: number;
  available_datasets: number;
  active_rules: number;
  hybrid_decisions: number;
  avg_neural_accuracy: number | null;
  best_neural_accuracy: number | null;
}

export interface DatasetRecord {
  id: number;
  name: string;
  file_path: string;
  row_count: number;
  column_count: number;
  columns_json: string;
  missing_values_count: number;
  duplicate_rows_count: number;
  target_column: string;
  description: string;
  created_at: string;
}

export interface ModelRecord {
  id: number;
  name: string;
  algorithm: string;
  dataset_name: string;
  target_column: string;
  feature_columns_json: string;
  artifact_path: string;
  accuracy: number;
  precision_score: number;
  recall_score: number;
  f1_score: number;
  roc_auc: number | null;
  training_time_sec: number;
  inference_time_ms: number;
  loss_history_json: string;
  confusion_matrix_json: string;
  class_labels_json: string;
  created_at: string;
}

export interface SymbolicRuleRecord {
  id: number;
  name: string;
  rule_text: string;
  conditions_json: string;
  logical_operator: string;
  conclusion_key: string;
  conclusion_value: string;
  priority: number;
  enabled: number;
  description: string;
  created_at: string;
  updated_at: string;
}

export interface KGEntityRecord {
  id: number;
  name: string;
  entity_type: string;
  properties_json: string;
  description: string;
  created_at: string;
}

export interface KGRelationshipRecord {
  id: number;
  source_id: number;
  target_id: number;
  relation_type: string;
  weight: number;
  source_name: string;
  source_type: string;
  target_name: string;
  target_type: string;
}

export interface ExperimentRecord {
  id: number;
  name: string;
  experiment_type: string;
  dataset_name: string;
  model_name: string;
  decision_policy: string;
  neural_accuracy: number | null;
  hybrid_accuracy: number | null;
  symbolic_rule_count: number;
  status: string;
  is_sample: number;
  metrics_json: string;
  notes: string;
  created_at: string;
}

export interface PredictionRecord {
  id: number;
  experiment_id: number | null;
  model_name: string;
  input_json: string;
  neural_prediction: string;
  neural_confidence: number;
  symbolic_prediction: string;
  hybrid_prediction: string;
  decision_policy: string;
  inference_time_ms: number;
  is_sample: number;
  created_at: string;
}

export interface DecisionExplanationRecord {
  id: number;
  prediction_id: number;
  input_json: string;
  neural_prediction: string;
  model_confidence: number;
  matched_rules_json: string;
  supporting_facts_json: string;
  contradictory_facts_json: string;
  hybrid_decision: string;
  explanation_text: string;
  reasoning_trace_json: string;
  decision_policy: string;
  symbolic_prediction: string;
  model_name: string;
  inference_time_ms: number;
  created_at: string;
}

export interface APIKeyRecord {
  id: number;
  key_name: string;
  key_prefix: string;
  role: string;
  is_active: number;
  created_at: string;
  last_used_at: string | null;
}

export interface WorkspaceState {
  summary: DashboardSummary;
  datasets: DatasetRecord[];
  models: ModelRecord[];
  rules: SymbolicRuleRecord[];
  kg_entities: KGEntityRecord[];
  kg_relationships: KGRelationshipRecord[];
  experiments: ExperimentRecord[];
  predictions: PredictionRecord[];
  explanations: DecisionExplanationRecord[];
  api_keys: APIKeyRecord[];
  table_counts: Record<string, number>;
}
