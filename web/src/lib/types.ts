export type VerdictType = 'positive' | 'negative' | 'inconclusive' | 'pending';

export interface SplitBoundaries {
  dev_start_utc?: string | null;
  dev_end_utc?: string | null;
  val_start_utc?: string | null;
  val_end_utc?: string | null;
  test_start_utc?: string | null;
  test_end_utc?: string | null;
  n_dev_timestamps?: number | null;
  n_val_timestamps?: number | null;
  n_test_timestamps?: number | null;
}

export interface PrimaryDecision {
  horizon_h?: number | null;
  verdict?: VerdictType | string | null;
  verdict_reason?: string | null;
  model_a?: string | null;
  model_b?: string | null;
  mae_a?: number | null;
  mae_b?: number | null;
  delta_mae?: number | null;
  relative_improvement_pct?: number | null;
  ci_low?: number | null;
  ci_high?: number | null;
  ci_level?: number | null;
  lag1_autocorr?: number | null;
  integrated_autocorr_time?: number | null;
  block_length?: number | null;
  n_independent_blocks?: number | null;
  n_obs?: number | null;
  n_resamples?: number | null;
  seed?: number | null;
}

export interface LowOxygenThreshold {
  threshold?: number | null;
  method?: string | null;
  quantile?: number | null;
  source_split?: string | null;
}

export interface SummaryData {
  status?: string;
  exported_utc?: string | null;
  oxygen_unit?: string;
  primary_horizon_h?: number | null;
  horizons?: number[];
  primary_decision?: PrimaryDecision;
  best_model_primary_horizon?: string | null;
  split_boundaries?: SplitBoundaries;
  embargo_check?: Record<string, unknown>;
  low_oxygen_threshold?: LowOxygenThreshold | null;
  early_warning_episode_count?: number | null;
  early_warning_scarcity?: boolean | null;
  paired_oxygen_and_sonar_hours?: number | null;
  observed_oxygen_hours?: number | null;
  total_hours?: number | null;
  site_id?: string | null;
  cage_id?: string | null;
  probe_id?: string | null;
  probe_depth_m?: number | null;
  date_start_utc?: string | null;
  date_end_utc?: string | null;
  vision_status?: string | null;
  figures?: string[];
  headline?: string | null;
  next_step?: string | null;
  caveats?: string[];
  decision_memo_markdown?: string | null;
}

export interface MetricRow {
  split?: string;
  subset_name: string;
  horizon_h: number;
  model_id: string;
  oxygen_unit?: string;
  n_origins: number;
  n_missing_preds?: number | null;
  mae: number | null;
  rmse: number | null;
  bias: number | null;
  coverage_80: number | null;
  coverage_90: number | null;
}

export interface WeeklyDeltaPoint {
  week_start_utc: string;
  horizon_h: number;
  mae_t1: number | null;
  mae_t2: number | null;
  delta_mae: number | null;
  n_origins: number;
}

export interface ComparisonRow extends PrimaryDecision {
  label?: string;
  subset_name?: string;
  split?: string;
}

export interface MetricsData {
  status?: string;
  oxygen_unit?: string;
  horizons?: number[];
  metrics: MetricRow[];
  weekly: WeeklyDeltaPoint[];
  comparisons: ComparisonRow[];
  early_warning?: Record<string, unknown>;
  missing_sonar_diagnostic?: MissingSonarDiagnostic | null;
}

export interface ForecastPoint {
  time_utc: string;
  horizon_h: number;
  observed_oxygen: number | null;
  oxygen_observed: boolean;
  school_depth_m: number | null;
  depth_spread_m: number | null;
  upper_share: number | null;
  sonar_coverage: number | null;
  has_paired_sonar: boolean;
  P: number | null;
  S: number | null;
  X: number | null;
  X_plus: number | null;
  X_plus_lag1: number | null;
  T0: number | null;
  T1: number | null;
  T2: number | null;
  T2_lag1: number | null;
  t1_q10: number | null;
  t1_q90: number | null;
  t2_q10: number | null;
  t2_q90: number | null;
}

export interface ForecastData {
  status?: string;
  oxygen_unit: string;
  primary_horizon_h: number | null;
  horizons: number[];
  split_boundaries: SplitBoundaries;
  early_warning_threshold: number | null;
  series_by_horizon: Record<string, ForecastPoint[]>;
}

export interface MissingSonarDiagnostic {
  n_observed_oxygen?: number | null;
  n_sonar_present?: number | null;
  n_sonar_missing?: number | null;
  missing_rate_overall?: number | null;
  day_n?: number | null;
  day_missing_n?: number | null;
  day_missing_rate?: number | null;
  night_n?: number | null;
  night_missing_n?: number | null;
  night_missing_rate?: number | null;
  oxygen_mean_present?: number | null;
  oxygen_median_present?: number | null;
  oxygen_mean_missing?: number | null;
  oxygen_median_missing?: number | null;
  fisher_exact_day_night?: {
    odds_ratio?: number | null;
    p_value?: number | null;
  } | null;
  mann_whitney_u_oxygen?: {
    statistic?: number | null;
    p_value?: number | null;
  } | null;
  low_oxygen_threshold?: number | null;
  fisher_exact_low_oxygen?: {
    odds_ratio_low_vs_normal?: number | null;
    p_value?: number | null;
    low_oxygen_n?: number | null;
    low_oxygen_missing_n?: number | null;
    low_oxygen_missing_rate?: number | null;
    normal_oxygen_n?: number | null;
    normal_oxygen_missing_n?: number | null;
    normal_oxygen_missing_rate?: number | null;
  } | null;
  night_definition_note?: string | null;
}

export interface AuditData {
  status?: string;
  sites?: string[];
  cages?: string[];
  probes?: string[];
  probe_depths_m?: number[];
  oxygen_unit?: string;
  start_utc?: string | null;
  end_utc?: string | null;
  total_rows?: number | null;
  observed_oxygen_hours?: number | null;
  sonar_present_hours?: number | null;
  paired_oxygen_and_sonar_hours?: number | null;
  median_step_hours?: number | null;
  longest_oxygen_gap_hours?: number | null;
  oxygen_min?: number | null;
  oxygen_max?: number | null;
  oxygen_mean?: number | null;
  oxygen_median?: number | null;
  split_row_counts?: Record<string, number>;
  split_boundaries?: SplitBoundaries;
  low_oxygen_threshold?: LowOxygenThreshold | null;
  all_split_episode_count?: number | null;
  missing_sonar_diagnostic?: MissingSonarDiagnostic | null;
  quality_flags_counts?: Record<string, number>;
  audit_markdown?: string | null;
}

export interface VisionSessionMetrics {
  session_id: string;
  camera_id?: string;
  split_role: string;
  n_frames: number;
  frame_resolution: string;
  frame_gap_note?: string;
  session_start_utc?: string | null;
  total_gt_boxes: number;
  total_pred_boxes: number;
  mean_gt_count: number;
  mean_pred_count: number;
  visible_count_mae: number;
  visible_count_bias: number;
  precision_50: number;
  recall_50: number;
  f1_50: number;
  precision_25?: number;
  recall_25?: number;
  f1_25?: number;
  idf1: number | null;
  idf1_status?: string;
  mean_runtime_ms_per_frame?: number;
  tracker_stats?: {
    total_tracks_created?: number;
    mean_track_len_frames?: number;
    max_track_len_frames?: number;
    mean_motion_px_across_frames?: number;
  };
  error_analysis?: {
    occlusion_recall_iou50?: {
      occluded_gt_boxes?: number;
      occluded_recall_50?: number;
      isolated_gt_boxes?: number;
      isolated_recall_50?: number;
    };
    density_stratified?: {
      median_gt_count_split?: number;
      low_density_frames?: number;
      low_density_mae?: number;
      low_density_mean_recall_50?: number;
      high_density_frames?: number;
      high_density_mae?: number;
      high_density_mean_recall_50?: number;
    };
    contrast_turbidity_stratified?: {
      median_contrast_std_split?: number;
      low_contrast_frames?: number;
      low_contrast_mae?: number;
      low_contrast_mean_recall_50?: number;
      high_contrast_frames?: number;
      high_contrast_mae?: number;
      high_contrast_mean_recall_50?: number;
    };
  };
}

export interface VisionData {
  status?: string;
  generated_utc?: string;
  dataset?: {
    name?: string;
    doi?: string;
    license?: string;
    paired_with_gifas?: boolean;
    archives_used?: string[];
  };
  session_split_policy?: string;
  calibration_session?: VisionSessionMetrics;
  held_out_eval_session?: VisionSessionMetrics;
  mistral_vision_docs_audit?: {
    checked_utc?: string;
    pixtral_large_24_11_status?: string;
    pixtral_large_24_11_deprecation_date?: string;
    pixtral_large_24_11_retirement_date?: string;
    pixtral_large_doc_replacement?: string;
    recommended_supported_model_id?: string;
    recommended_edge_model_id?: string;
    vision_guide_final_url?: string;
    model_pricing_usd_per_1m_tokens?: Record<
      string,
      { input?: number; cached_input?: number; output?: number }
    >;
  };
  mistral_vision_api_benchmark?: {
    status?: string;
    model_id?: string;
    frames_requested?: number;
    frames_completed?: number;
    note?: string;
  };
  sample_annotated_figure?: string;
  caveats?: string[];
  activity_rows?: number;
}

export interface ManifestEntry {
  file_name?: string;
  local_path?: string;
  source_name?: string;
  doi?: string;
  license?: string;
  size_bytes?: number | string | null;
  md5?: string | null;
  sha256?: string | null;
  kind?: string | null;
  notes?: string | null;
}

export interface ProvenanceData {
  status?: string;
  exported_utc?: string;
  data_manifest_count?: number;
  data_manifest: ManifestEntry[];
  vision_manifest_count?: number;
  vision_manifest: ManifestEntry[];
  benchmark_config: {
    model_repo?: string | null;
    model_revision_sha?: string | null;
    device?: string | null;
    context_window?: number | null;
    horizons?: number[] | null;
    splits?: number[] | null;
    seeds?: number | number[] | null;
  };
  package_versions: Record<string, string>;
}

export type DataSourceMode = 'api' | 'static' | 'empty';

export interface FishstralBundle {
  loading: boolean;
  dataSource: DataSourceMode;
  availableFigures: string[];
  summary: SummaryData | null;
  metrics: MetricsData | null;
  forecast: ForecastData | null;
  audit: AuditData | null;
  vision: VisionData | null;
  provenance: ProvenanceData | null;
  refresh: () => void;
  figureUrl: (filename: string) => string;
}
