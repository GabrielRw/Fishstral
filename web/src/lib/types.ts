export type DatasetId = 'gifas' | 'preore' | 'royer';

export type VerdictType = 'positive' | 'negative' | 'inconclusive' | 'pending';

export interface DatasetOverlapAudit {
  royer_is_strict_subset_of_preore_c1?: boolean;
  independent_farm?: boolean;
  royer_rows?: number;
  matched_utc_rows?: number;
  max_abs_outlet_oxygen_diff_mg_l?: number;
  max_abs_inlet_oxygen_diff_mg_l?: number;
  max_abs_temp_diff_c?: number;
  royer_extra_columns?: string[];
  overlap_note?: string;
}

export interface DatasetEntry {
  id: DatasetId;
  label: string;
  water_type?: string;
  oxygen_unit?: string;
  source_doi?: string;
  primary_horizon_h?: number;
  best_model_1h?: string;
  n_models?: number;
  observed_oxygen_hours?: number;
  has_sonar_behavior?: boolean;
  independent_site?: boolean;
  overlap_note?: string | null;
  headline?: string;
  caveats?: string[];
  paths?: {
    summary?: string;
    metrics?: string;
    forecast_series?: string;
    audit?: string;
  };
}

export interface DatasetsIndex {
  exported_utc?: string;
  default_dataset_id?: DatasetId;
  overlap_audit?: DatasetOverlapAudit;
  datasets: DatasetEntry[];
}

export interface PilotCadence {
  raw_sensor_minutes?: number;
  aligned_model_bin_minutes?: number;
  video_continuous_fps?: number;
  video_event_burst_fps?: number;
  primary_horizon_minutes?: number;
  continuity_horizon_minutes?: number;
}

export interface PilotPhase {
  id: string;
  name: string;
  items: string[];
}

export interface PilotReadinessGate {
  id: string;
  requirement: string;
  artifact: string;
}

export interface PilotProtocolData {
  title?: string;
  exported_utc?: string;
  mode?: string;
  target_species?: string;
  minimum_duration_days?: number;
  target_paired_hours?: number;
  target_independent_blocks?: number;
  target_low_oxygen_excursions?: number;
  cadence?: PilotCadence;
  phases?: PilotPhase[];
  readiness_gates?: PilotReadinessGate[];
}

export interface SplitBoundaries {
  dev_start_utc?: string | null;
  dev_end_utc?: string | null;
  val_start_utc?: string | null;
  val_end_utc?: string | null;
  test_start_utc?: string | null;
  test_end_utc?: string | null;
  dev_fraction?: number | null;
  val_fraction?: number | null;
  test_fraction?: number | null;
  n_dev_timestamps?: number | null;
  n_val_timestamps?: number | null;
  n_test_timestamps?: number | null;
  n_unique_timestamps?: number | null;
  boundary_rule?: string | null;
  embargo_rule?: string | null;
}

export interface PrimaryDecision {
  comparison?: string | null;
  horizon_h?: number | null;
  split?: string | null;
  subset_name?: string | null;
  oxygen_unit?: string | null;
  verdict?: VerdictType | string | null;
  verdict_reason?: string | null;
  model_a?: string | null;
  model_b?: string | null;
  mae_a?: number | null;
  mae_b?: number | null;
  delta_mae?: number | null;
  mean_diff?: number | null;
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
  oxygen_unit?: string | null;
  method?: string | null;
  quantile?: number | null;
  source_split?: string | null;
  source_splits?: string[];
  n_samples?: number | null;
}

export interface SummaryData {
  status?: string;
  dataset_id?: DatasetId;
  exported_utc?: string | null;
  oxygen_unit?: string;
  primary_horizon_h?: number | null;
  horizons?: number[];
  models_evaluated?: string[];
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
  independent_site?: boolean;
  overlap_note?: string | null;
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
  n_total_eligible?: number | null;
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

export interface EarlyWarningThresholdResult {
  alert_threshold?: number | null;
  n_alerts?: number | null;
  n_false_alerts?: number | null;
  false_alerts_per_day?: number | null;
  episodes_detected?: number | null;
  episodes_detected_pre_onset?: number | null;
  event_recall?: number | null;
  pre_onset_event_recall?: number | null;
  mean_lead_time_h?: number | null;
  median_lead_time_h?: number | null;
}

export interface EarlyWarningModelEntry {
  raw_threshold?: EarlyWarningThresholdResult;
  matched_false_alert_budget?: EarlyWarningThresholdResult;
  budget_tuning_note?: string;
}

export interface EarlyWarningBlock {
  threshold?: number | null;
  split?: string;
  horizon_h?: number | null;
  subset_name?: string;
  false_alert_budget_per_day?: number | null;
  episode_count?: number | null;
  episode_scarcity?: boolean | null;
  scarcity_note?: string | null;
  total_evaluated_days?: number | null;
  models?: Record<string, EarlyWarningModelEntry>;
}

export interface EarlyWarningThresholdGroup {
  threshold_info?: LowOxygenThreshold;
  horizons?: Record<string, EarlyWarningBlock>;
}

export interface MetricsData {
  status?: string;
  oxygen_unit?: string;
  horizons?: number[];
  metrics: MetricRow[];
  weekly: WeeklyDeltaPoint[];
  comparisons: ComparisonRow[];
  early_warning?: EarlyWarningBlock;
  early_warning_all_thresholds?: Record<string, EarlyWarningThresholdGroup>;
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
  inlet_oxygen_value: number | null;
  inlet_temperature_c: number | null;
  temperature_c: number | null;
  has_paired_sonar: boolean;
  P: number | null;
  S: number | null;
  OLS: number | null;
  X: number | null;
  X_plus: number | null;
  X_plus_lag1: number | null;
  X_res: number | null;
  X_plus_res: number | null;
  AquaPatch: number | null;
  T0: number | null;
  T1: number | null;
  T2: number | null;
  T2_lag1: number | null;
  T0_28M: number | null;
  T1_28M: number | null;
  T2_28M: number | null;
  t1_q10: number | null;
  t1_q90: number | null;
  t2_q10: number | null;
  t2_q90: number | null;
  t1_28m_q10: number | null;
  t1_28m_q90: number | null;
  t2_28m_q10: number | null;
  t2_28m_q90: number | null;
}

export interface ForecastData {
  status?: string;
  oxygen_unit: string;
  primary_horizon_h: number | null;
  horizons: number[];
  models?: string[];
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
    odds_ratio_night_vs_day?: number | null;
    p_value?: number | null;
  } | null;
  mann_whitney_u_oxygen?: {
    statistic?: number | null;
    u_statistic?: number | null;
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
  tracker_id?: string;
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
  tp_50?: number;
  fp_50?: number;
  fn_50?: number;
  precision_50: number;
  recall_50: number;
  f1_50: number;
  precision_25?: number;
  recall_25?: number;
  f1_25?: number;
  idf1: number | null;
  idf1_status?: string;
  latency_ms_per_frame?: number;
  mean_runtime_ms_per_frame?: number;
  tracker_stats?: {
    total_tracks_created?: number;
    total_tracks_removed?: number;
    stage1_matches?: number;
    stage2_recoveries?: number;
    unconfirmed_matches?: number;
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

export interface RacewayFeatureStat {
  mean?: number | null;
  std?: number | null;
  min?: number | null;
  max?: number | null;
  n_valid_frames?: number | null;
}

export interface RacewaySessionFeatures {
  coordinate_space?: string;
  depth_calibration_status?: string;
  frame_count?: number;
  inlet_crowding_index?: RacewayFeatureStat;
  spatial_entropy?: RacewayFeatureStat;
  surface_zone_share?: RacewayFeatureStat;
  school_dispersion_norm?: RacewayFeatureStat;
  optical_flow_mean_px?: RacewayFeatureStat;
  optical_flow_p95_px?: RacewayFeatureStat;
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
  calibration_internal_val?: VisionSessionMetrics;
  held_out_eval_session?: VisionSessionMetrics;
  detector_comparison?: {
    classical_opencv_kalman?: Record<string, VisionSessionMetrics>;
    yolov8n_bytetrack?: Record<string, VisionSessionMetrics>;
    deltas_yolo_minus_classical?: Record<string, Record<string, number>>;
  };
  raceway_features_summary?: {
    coordinate_space?: string;
    depth_calibration_status?: string;
    yolov8n_bytetrack?: Record<string, RacewaySessionFeatures>;
    classical_opencv_kalman?: Record<string, RacewaySessionFeatures>;
  };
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
  comparison_figure?: string;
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
  trout_manifest_count?: number;
  trout_manifest: ManifestEntry[];
  vision_manifest_count?: number;
  vision_manifest: ManifestEntry[];
  total_manifest_entries?: number;
  benchmark_config: {
    model_repo?: string | null;
    model_revision_sha?: string | null;
    model_28m_repo?: string | null;
    model_28m_revision_sha?: string | null;
    device?: string | null;
    context_window?: number | null;
    horizons?: number[] | null;
    splits?: number[] | null;
    seeds?: number | number[] | null;
    bootstrap_resamples?: number | null;
    early_warning_quantile?: number | null;
  };
  package_versions: Record<string, string>;
}

export type DataSourceMode = 'api' | 'static' | 'empty';

export interface FishstralBundle {
  loading: boolean;
  datasetLoading: boolean;
  dataSource: DataSourceMode;
  availableFigures: string[];
  datasets: DatasetsIndex | null;
  activeDatasetId: DatasetId;
  activeDatasetMeta: DatasetEntry | null;
  setActiveDatasetId: (id: DatasetId) => void;
  pilotProtocol: PilotProtocolData | null;
  summary: SummaryData | null;
  metrics: MetricsData | null;
  forecast: ForecastData | null;
  audit: AuditData | null;
  vision: VisionData | null;
  provenance: ProvenanceData | null;
  refresh: () => void;
  figureUrl: (filename: string) => string;
}
