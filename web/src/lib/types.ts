export type DatasetId = 'preore_20min' | 'iot_5min' | 'preore' | 'gifas' | 'royer';

export type VerdictType = 'positive' | 'negative' | 'inconclusive' | 'pending';

export type ManifestGroupKey =
  | 'gifas'
  | 'trout'
  | 'vision'
  | 'vision_expanded'
  | 'highfreq'
  | 'feeding'
  | 'continuous_video'
  | 'iot_raw_ops'
  | 'external_validation';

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
  track?: string;
  cadence_label?: string;
  cadence_minutes?: number;
  water_type?: string;
  oxygen_unit?: string;
  source_doi?: string;
  primary_horizon_h?: number;
  primary_horizon_min?: number;
  best_model_1h?: string;
  best_model_primary?: string;
  n_models?: number;
  observed_oxygen_hours?: number;
  observed_oxygen_rows?: number;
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
  track?: string;
  requirement: string;
  artifact: string;
}

export interface PilotProtocolData {
  title?: string;
  architecture?: string;
  exported_utc?: string;
  mode?: string;
  target_species?: string;
  minimum_duration_days?: number;
  target_paired_hours?: number;
  target_independent_blocks?: number;
  target_low_oxygen_excursions?: number;
  cadence?: PilotCadence;
  tracks?: {
    track_1?: string;
    track_2?: string;
  };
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
  horizon_min?: number | null;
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
  track?: string;
  cadence_minutes?: number | null;
  cadence_label?: string | null;
  exported_utc?: string | null;
  oxygen_unit?: string;
  primary_horizon_h?: number | null;
  primary_horizon_min?: number | null;
  horizons?: number[];
  horizons_min?: number[];
  horizon_labels?: Record<string, string>;
  models_evaluated?: string[];
  primary_decision?: PrimaryDecision;
  best_model_primary_horizon?: string | null;
  best_model_1h?: string | null;
  split_boundaries?: SplitBoundaries;
  embargo_check?: Record<string, unknown>;
  low_oxygen_threshold?: LowOxygenThreshold | null;
  p05_threshold?: LowOxygenThreshold | null;
  early_warning_episode_count?: number | null;
  early_warning_scarcity?: boolean | null;
  paired_oxygen_and_sonar_hours?: number | null;
  observed_oxygen_hours?: number | null;
  observed_oxygen_rows?: number | null;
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
  horizon_min?: number | null;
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
  horizon_min?: number | null;
  subset_name?: string;
  false_alert_budget_per_day?: number | null;
  episode_count?: number | null;
  episode_scarcity?: boolean | null;
  scarcity_note?: string | null;
  total_evaluated_days?: number | null;
  models?: Record<string, EarlyWarningModelEntry>;
}

export interface EarlyWarningThresholdGroup {
  label?: string;
  threshold?: number | null;
  threshold_info?: LowOxygenThreshold;
  horizons?: Record<string, EarlyWarningBlock>;
}

export interface MetricsData {
  status?: string;
  oxygen_unit?: string;
  cadence_minutes?: number | null;
  horizons?: number[];
  horizons_min?: number[];
  horizon_labels?: Record<string, string>;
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
  horizon_min?: number | null;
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
  primary_horizon_min?: number | null;
  horizons: number[];
  horizons_min?: number[];
  horizon_labels?: Record<string, string>;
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
  cadence_minutes?: number | null;
  start_utc?: string | null;
  end_utc?: string | null;
  total_rows?: number | null;
  observed_oxygen_hours?: number | null;
  observed_oxygen_rows?: number | null;
  sonar_present_hours?: number | null;
  paired_oxygen_and_sonar_hours?: number | null;
  median_step_hours?: number | null;
  median_step_minutes?: number | null;
  longest_oxygen_gap_hours?: number | null;
  step_diff_mad_sigma?: number | null;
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

export interface AerationReplayPolicy {
  episodes_total: number;
  episodes_preempted: number;
  preemption_rate: number;
  mean_lead_min: number | null;
  median_lead_min: number | null;
  total_episode_exposure_min: number;
  reactive_exposure_min: number;
  policy_exposure_min: number;
  avoided_exposure_min: number;
  avoided_exposure_pct_of_reactive: number;
  n_triggers: number;
  n_false_alerts: number;
  trigger_hours_per_day: number;
  duty_overhead_hours_per_day: number;
  false_alerts_per_day: number;
  label: string;
  kind: 'reactive' | 'proactive' | string;
  eligible_origins?: number;
}

export interface AerationReplayThreshold {
  label: string;
  threshold_mg_l: number;
  derivation?: string;
  n_ticks_below: number;
  episodes_total: number;
  policies: Record<string, AerationReplayPolicy>;
}

export interface AerationReplayData {
  status?: string;
  is_offline_replay: boolean;
  dataset_id?: string;
  site_id?: string;
  oxygen_unit?: string;
  split?: string;
  test_start_utc?: string;
  test_end_utc?: string;
  n_test_ticks?: number;
  total_test_days?: number;
  cadence_min?: number;
  valve_ramp_min?: number;
  lookahead_minutes?: number[];
  preemption_window_min?: number;
  disclaimer?: string;
  welfare_reference_7_0?: {
    threshold_mg_l?: number;
    n_ticks_below?: number;
    episodes_total?: number;
    note?: string;
  };
  thresholds: Record<string, AerationReplayThreshold>;
}

export interface FeedingClassifierMetrics {
  accuracy: number;
  macro_f1: number;
  confusion_matrix?: number[][];
  labels?: string[];
  per_class?: Record<
    string,
    { precision?: number; recall?: number; f1?: number; support?: number }
  >;
}

export interface FeedingBinaryStats {
  auroc?: number;
  f1?: number;
  precision?: number;
  recall?: number;
  support_positive?: number;
  support_negative?: number;
}

export interface FeedingFeatureImportanceRow {
  feature: string;
  rf_gini_importance?: number;
  rf_train_perm_importance_mean?: number;
  rf_train_perm_importance_std?: number;
  lr_mean_abs_std_coef?: number;
  lr_train_perm_importance_mean?: number;
  lr_train_perm_importance_std?: number;
}

export interface PillarAFeedingSummary {
  generated_utc?: string;
  source_repo?: string;
  source_commit_sha?: string;
  paper_citation?: string;
  split_info?: {
    raw_total_windows?: number;
    excluded_intro_windows?: number;
    total_windows?: number;
    train_windows?: number;
    embargo_windows?: number;
    test_windows?: number;
    embargo_seconds?: number;
    min_gap_end_to_start_s?: number;
    zero_overlap_verified?: boolean;
  };
  classifiers?: Record<string, FeedingClassifierMetrics>;
  binary_tasks?: {
    feeding_vs_cessation?: Record<
      string,
      {
        feeding_positive?: FeedingBinaryStats;
        cessation_positive?: FeedingBinaryStats;
      }
    >;
    strong_vs_reduced?: Record<string, FeedingBinaryStats>;
    notes?: string;
  };
  feature_importance?: {
    source_split?: string;
    ranked_by_rf_gini?: FeedingFeatureImportanceRow[];
  };
  latency?: {
    device?: string;
    working_resolution?: string;
    sample_fps?: number;
    total_windows?: number;
    end_to_end_ms_per_window?: number;
    end_to_end_ms_per_frame?: number;
    realtime_factor_vs_1s_window?: number;
    decode_resize_ms_per_window?: number;
    feature_compute_ms_per_window?: number;
  };
  caveats?: string[];
}

export interface ContinuousFaultInjectionResult {
  is_offline_fault_injection?: boolean;
  description?: string;
  injected_channels?: string[];
  onset_second?: number;
  detected?: boolean;
  detection_delay_s?: number | null;
  confounded_by_baseline_drift_at_onset?: boolean;
  injected_channel_detected?: boolean;
  injected_channel_delay_s?: number | null;
  injected_channel_peak_z?: number | null;
  onset_score_delta_vs_normal?: number | null;
  mean_score_delta_vs_normal?: number | null;
  max_score_delta_vs_normal?: number | null;
  pre_injection_false_alarms?: number | null;
  post_injection_recall?: number | null;
  post_injection_alert_count?: number | null;
  post_injection_seconds?: number | null;
  peak_mad_z?: number | null;
  peak_isoforest_score?: number | null;
  peak_anomaly_score?: number | null;
  first_trigger_dominant_feature?: string | null;
}

export interface PillarBContinuousSummary {
  generated_utc?: string;
  dataset?: {
    name?: string;
    doi?: string;
    license?: string;
    clip_file?: string;
  };
  video?: {
    file_name?: string;
    resolution_width?: number;
    resolution_height?: number;
    native_fps?: number;
    reported_duration_s?: number;
    effective_duration_s?: number;
    sample_fps?: number;
    total_frames_processed?: number;
  };
  tracking_metrics?: {
    visible_count_mean?: number;
    visible_count_max?: number;
    active_tracks_mean?: number;
    active_tracks_max?: number;
    total_tracks_created?: number;
    unique_confirmed_tracks?: number;
    mean_track_len_frames?: number;
    max_track_len_frames?: number;
    mean_track_duration_s?: number;
    max_track_duration_s?: number;
    stage1_matches?: number;
    stage2_recoveries?: number;
    stage2_recovery_share?: number;
  };
  latency_ms_per_frame?: {
    detect_ms?: { mean?: number; median?: number; p95?: number };
    track_ms?: { mean?: number; median?: number; p95?: number };
    features_ms?: { mean?: number; median?: number; p95?: number };
    total_ms?: { mean?: number; median?: number; p95?: number };
    effective_fps?: number;
  };
  baseline_normal_evaluation?: {
    evaluation_seconds?: number[];
    n_evaluation_seconds?: number;
    in_sample_baseline_alerts?: number;
    false_alarm_count?: number;
    false_alarm_rate?: number;
    false_alerts_per_minute?: number;
    mad_only_false_alarms?: number;
    isoforest_only_false_alarms?: number;
    false_alarms_by_dominant_feature?: Record<string, number>;
    persistence_ablation_post_hoc?: {
      note?: string;
      consecutive_2s_alerts?: number;
      consecutive_2s_rate?: number;
      consecutive_3s_alerts?: number;
      consecutive_3s_rate?: number;
    };
  };
  is_offline_fault_injection?: boolean;
  offline_fault_injection_note?: string;
  offline_fault_injection_results?: Record<string, ContinuousFaultInjectionResult>;
}

export interface Track2CameraData {
  status?: string;
  exported_utc?: string;
  pairing_status?: string;
  headline?: string;
  pillar_a_feeding?: {
    summary?: PillarAFeedingSummary;
  };
  pillar_b_continuous_anomaly?: {
    is_offline_fault_injection?: boolean;
    summary?: PillarBContinuousSummary;
    timeline_rows?: number;
    caveat?: string;
  };
  pillar_c_cross_camera_vision?: {
    summary?: VisionData;
    caveat?: string;
  };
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
  manifest_group?: ManifestGroupKey | string;
}

export interface ProvenanceData {
  status?: string;
  exported_utc?: string;
  manifest_group_counts?: Record<string, number>;
  data_manifest_count?: number;
  data_manifest: ManifestEntry[];
  trout_manifest_count?: number;
  trout_manifest: ManifestEntry[];
  vision_manifest_count?: number;
  vision_manifest: ManifestEntry[];
  vision_expanded_manifest_count?: number;
  vision_expanded_manifest?: ManifestEntry[];
  highfreq_manifest_count?: number;
  highfreq_manifest: ManifestEntry[];
  feeding_manifest_count?: number;
  feeding_manifest: ManifestEntry[];
  continuous_video_manifest_count?: number;
  continuous_video_manifest: ManifestEntry[];
  iot_raw_ops_manifest_count?: number;
  iot_raw_ops_manifest?: ManifestEntry[];
  external_validation_manifest_count?: number;
  external_validation_manifest?: ManifestEntry[];
  all_manifest_entries?: ManifestEntry[];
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

export interface TimestralOpsPackage {
  name?: string;
  version?: string;
  commit?: string;
  license?: string;
}

export interface EventClassifierMatchedBudget {
  episodes_total?: number;
  episodes_preempted?: number;
  pre_onset_episode_recall?: number | null;
  episodes_preempted_20_60m?: number;
  pre_onset_20_60m_recall?: number | null;
  episodes_raw_detected?: number;
  raw_episode_recall?: number | null;
  mean_lead_min?: number | null;
  median_lead_min?: number | null;
  mean_lead_20_60m_min?: number | null;
  n_alerts?: number;
  n_proactive_alerts?: number;
  n_false_alerts?: number;
  false_alerts_per_day?: number | null;
  total_days?: number | null;
}

export interface EventClassifierModelMetrics {
  pre_onset_auroc?: number | null;
  pre_onset_pr_auc?: number | null;
  pre_onset_brier_raw?: number | null;
  any_next3_auroc?: number | null;
  any_next3_pr_auc?: number | null;
  selected_mode?: string | null;
  matched_budget_test?: EventClassifierMatchedBudget;
  val_f1_test?: EventClassifierMatchedBudget | null;
  oracle_matched_budget_test?: {
    oracle_score_threshold?: number | null;
    pre_onset_episode_recall?: number | null;
    episodes_preempted?: number | null;
    raw_episode_recall?: number | null;
    mean_lead_min?: number | null;
    false_alerts_per_day?: number | null;
  } | null;
  fit_time_s?: number | null;
  predict_time_s?: number | null;
}

export interface EventClassifierThreshold {
  label?: string;
  threshold_mg_l?: number;
  dev_ge_thr_origins?: number;
  dev_pre_onset_positives?: number;
  val_ge_thr_origins?: number;
  val_pre_onset_positives?: number;
  test_eligible_origins?: number;
  test_ge_thr_origins?: number;
  test_pre_onset_positives?: number;
  episodes_total?: number;
  target_fa_per_day?: number;
  models?: Record<string, EventClassifierModelMetrics>;
}

export interface EventClassifierSummary {
  experiment?: string;
  dataset?: string;
  model_repo?: string;
  device?: string;
  encoding_mode?: string;
  window_len?: number;
  lookahead_minutes?: number[];
  channels?: string[];
  counts?: {
    dev_eligible?: number;
    val_eligible?: number;
    test_eligible?: number;
    timestral_dev_note?: string;
  };
  acute_7_0_counts?: Record<
    string,
    { n_eligible?: number; y_any_next3?: number; y_pre_onset?: number; episodes?: number; ticks_below?: number }
  >;
  mutation_invariance?: {
    passed?: boolean;
    origin_utc?: string;
    n_future_rows_mutated?: number;
    window_max_abs_diff?: number;
    SummaryStats_LogReg_prob_diff?: number;
    TimestralOps_5M_pure_prob_diff?: number;
    TimestralOps_5M_hybrid_prob_diff?: number;
    cached_vs_direct_parity_pure?: number;
    cached_vs_direct_parity_hybrid?: number;
  };
  thresholds?: Record<string, EventClassifierThreshold>;
  verdict_prose?: string;
}

export interface FeedingTimestralModelEntry {
  name?: string;
  selected_mode?: string;
  multiclass?: {
    accuracy?: number | null;
    macro_f1?: number | null;
    confusion_matrix?: number[][];
    labels?: string[];
  };
  binary_tasks?: {
    feeding_vs_cessation?: {
      feeding_positive?: FeedingBinaryStats;
      cessation_positive?: FeedingBinaryStats;
    };
    strong_vs_reduced?: FeedingBinaryStats;
  };
  latency?: {
    fit_ms_total?: number | null;
    test_predict_ms_per_window?: number | null;
    extraction_ms_per_window?: number | null;
    extraction_plus_predict_ms_per_window?: number | null;
  };
}

export interface FeedingTimestralTelecineClip {
  file_name?: string;
  label?: string;
  reported_frames?: number;
  dup_offset_mod6?: number;
  dup_frac_below_threshold?: number;
  estimated_true_fps?: number;
  dedup_max_dropped_diff?: number;
  dedup_min_kept_diff?: number;
  dedup_unique_frames_per_valid_window?: number;
  naive_15fps_trough_mod3?: number;
}

export interface FeedingTimestralSummary {
  generated_utc?: string;
  experiment?: string;
  model_repo?: string;
  model_sha?: string;
  device?: string;
  split_info?: {
    raw_total_windows?: number;
    excluded_intro_windows?: number;
    train_windows?: number;
    embargo_windows?: number;
    test_windows?: number;
    zero_overlap_verified?: boolean;
    min_gap_end_to_start_s?: number;
  };
  telecine_audit?: {
    finding?: string;
    dup_diff_threshold?: number;
    per_clip?: Record<string, FeedingTimestralTelecineClip>;
  };
  extraction_latency_dedup_25fps?: {
    end_to_end_ms_per_window?: number;
    realtime_factor_vs_1s_window?: number;
    effective_fps?: number;
    sequence_steps?: number;
  };
  baselines_5fps?: Record<string, FeedingTimestralModelEntry>;
  models_dedup_25fps?: Record<string, FeedingTimestralModelEntry>;
  models_raw_15fps_telecine?: Record<string, FeedingTimestralModelEntry>;
  best_clean_timestral_ops?: string;
  caveats?: string[];
}

export interface ImputationMetricRow {
  site_id: string;
  oxygen_unit: string;
  cadence_min: number;
  gap_len_steps: number;
  gap_len_hours: number;
  method: string;
  strictly_retrospective_offline_only: boolean;
  n_blocks: number;
  n_masked_points: number;
  mae: number;
  rmse: number;
  pinball_loss: number | null;
  coverage_80: number | null;
  mean_width_80: number | null;
  mean_latency_s_per_block: number | null;
  mae_reduction_vs_linear_pct: number | null;
  mae_reduction_vs_forward_pct: number | null;
}

export interface ImputationAssertionEntry {
  n_blocks_checked?: number;
  bit_identical_passed?: number;
  finite_passed?: number;
  monotone_quantiles_passed?: number | null;
  strategy_match_passed?: number | null;
  all_passed?: boolean;
  total_wall_s?: number;
}

export interface ImputationSummary {
  experiment?: string;
  strictly_retrospective_offline_only?: boolean;
  causality_notice?: string;
  device?: string;
  left_context_ticks?: number;
  right_context_ticks?: number;
  gap_lengths_ticks?: number[];
  symmetric_averaging?: boolean;
  clip_nonnegative?: boolean;
  models?: Record<string, { repo?: string; revision?: string; load_time_s?: number }>;
  assertions?: Record<string, ImputationAssertionEntry>;
  all_assertions_passed?: boolean;
  metrics?: ImputationMetricRow[];
}

export interface TimestralOpsData {
  status?: string;
  exported_utc?: string;
  package?: TimestralOpsPackage;
  event_classifier?: EventClassifierSummary | null;
  feeding_timestral?: FeedingTimestralSummary | null;
  imputation?: ImputationSummary | null;
}

export interface ConformalEmbargoAudit {
  val_start_utc?: string;
  test_start_utc?: string;
  raw_val_rows?: number;
  val_embargoed_rows?: number;
  embargo_dropped_rows?: number;
  val_unique_origins_raw?: number;
  val_unique_origins_embargoed?: number;
  val_max_target_utc?: string;
  test_rows?: number;
  test_unique_origins?: number;
  test_min_origin_utc?: string;
  test_max_origin_utc?: string;
  origin_overlap_count?: number;
}

export interface TwoSidedCqrLevel {
  nominal_level: number;
  alpha: number;
  mean_raw_coverage: number;
  mean_cqr_coverage: number;
  mean_raw_width: number;
  mean_cqr_width: number;
  per_horizon?: Record<
    string,
    {
      horizon_min: number;
      q_hat: number;
      raw_coverage: number;
      cqr_coverage: number;
      raw_mean_width: number;
      cqr_mean_width: number;
      width_pct_change: number;
    }
  >;
}

export interface ConformalBlendEntry {
  primary_model?: string;
  secondary_model?: string;
  mean_test_mae_across_horizons?: number;
  mean_ref_test_mae_across_horizons?: Record<string, number>;
  weights_primary_by_horizon_min?: Record<string, number>;
}

export interface ConformalAnchorPoint {
  policy_id?: string;
  label?: string;
  episodes_total: number;
  episodes_preempted: number;
  preemption_rate: number;
  mean_lead_min: number | null;
  median_lead_min: number | null;
  avoided_exposure_min: number;
  duty_overhead_hours_per_day: number;
  false_alerts_per_day: number;
}

export interface ConformalBudgetPoint {
  budget_fa_per_day?: number;
  selected_on_val_family?: string;
  target_budget_fa_per_day: number;
  budget_feasible_on_val: boolean;
  alpha: number;
  val_episodes_total: number;
  val_episodes_preempted: number;
  val_preemption_rate: number;
  val_false_alerts_per_day: number;
  test_episodes_total: number;
  test_episodes_preempted: number;
  test_preemption_rate: number;
  test_false_alerts_per_day: number;
  test_avoided_exposure_min: number;
  test_mean_lead_min: number | null;
  test_duty_overhead_hours_per_day: number;
}

export interface ConformalFamilyEntry {
  label?: string;
  kind?: string;
  val_budget_points?: Record<string, ConformalBudgetPoint>;
}

export interface ConformalThresholdBlock {
  label?: string;
  threshold_mg_l: number;
  val_episodes_total: number;
  test_episodes_total: number;
  uncalibrated_anchors?: Record<string, ConformalAnchorPoint>;
  conformal_families?: Record<string, ConformalFamilyEntry>;
  val_selected_sweet_spots?: Record<string, ConformalBudgetPoint>;
}

export interface ConformalTriggerData {
  status?: string;
  is_offline_replay: boolean;
  exported_utc?: string;
  dataset_id?: string;
  oxygen_unit?: string;
  valve_ramp_min?: number;
  disclaimer?: string;
  embargo_audit?: ConformalEmbargoAudit;
  cqr?: {
    two_sided_cqr?: Record<string, Record<string, TwoSidedCqrLevel>>;
  };
  blends?: Record<string, ConformalBlendEntry>;
  pareto?: {
    is_offline_replay?: boolean;
    val_days?: number;
    test_days?: number;
    thresholds?: Record<string, ConformalThresholdBlock>;
  };
  pareto_row_count?: number;
}

export interface YoloV2SourceAudit {
  source_id: string;
  raw_images_found: number;
  kept_images: number;
  kept_boxes: number;
  invalid_boxes_skipped: number;
  excluded_ts_train_leakage_count: number;
  excluded_duplicate_sha_count: number;
  session_prefixes?: string[];
}

export interface YoloV2GenMetrics {
  tracker_id?: string;
  n_frames: number;
  total_gt_boxes: number;
  total_pred_boxes: number;
  precision_50: number;
  recall_50: number;
  f1_50: number;
  precision_25?: number;
  recall_25?: number;
  f1_25?: number;
  visible_count_mae: number;
  visible_count_bias: number;
  large_salmon_recall_50?: number;
  medium_salmon_recall_50?: number;
  small_salmon_recall_50?: number;
  occluded_salmon_recall_50?: number;
  stage1_matches?: number | null;
  stage2_recoveries?: number | null;
  latency_ms_per_frame?: number;
  idf1?: number | null;
}

export interface YoloV2Data {
  status?: string;
  exported_utc?: string;
  generated_utc?: string;
  zero_leakage_verified_images_checked?: number;
  ts_train_touched_for_training_or_tuning?: boolean;
  dataset_audit?: {
    ts_train_fingerprints_checked?: number;
    ts_train_leakage_violations_in_built_dataset?: number;
    total_ts_train_candidates_excluded?: number;
    sources?: YoloV2SourceAudit[];
    dataset_split?: {
      train_images?: number;
      train_boxes?: number;
      val_images?: number;
      val_boxes?: number;
      extra_kept_boxes_beyond_cs_train?: number;
    };
  };
  training?: {
    epochs_completed?: number;
    elapsed_seconds?: number;
    device?: string;
    internal_val_ultralytics_metrics?: {
      mAP50?: number;
      mAP50_95?: number;
      precision?: number;
      recall?: number;
    };
  };
  yolo_v2_detector_config?: {
    conf_threshold?: number;
    nms_iou_threshold?: number;
  };
  cs_internal_val_comparison?: Record<string, YoloV2GenMetrics>;
  held_out_ts_train_comparison?: Record<string, YoloV2GenMetrics>;
  deltas_ts_train_v2_minus_v1?: Record<string, number>;
  deltas_ts_train_v2_minus_v0?: Record<string, number>;
}

export interface SafetyEpisodeRecall {
  episodes?: number;
  episodes_detected?: number;
  episode_recall?: number;
  per_tick_recall?: number;
  per_tick_recall_ci95?: number[];
  labeled_fault_ticks?: number;
}

export interface SafetyFaultEpisode {
  detected?: boolean;
  detected_utc?: string;
  latency_minutes_vs_label_onset?: number;
  latency_ticks_from_first_missing_tick?: number;
  per_tick_recall?: number;
  labeled_fault_ticks?: number;
  isolated_fault_ticks?: number;
}

export interface SafetyNaiveAlarm {
  threshold_mg_l?: number;
  alarm_onsets?: number;
  alarm_onsets_per_day?: number;
}

export interface SafetyCriticalEpisodes {
  threshold_mg_l?: number;
  n_episodes?: number;
  n_single_tick_episodes?: number;
  supervisor_captured?: number;
  supervisor_capture_rate?: number;
  supervisor_capture_ci95?: number[];
  naive_7_0_captured?: number;
  naive_7_0_capture_rate?: number;
}

export interface SafetyOxygenWindow {
  days?: number;
  ticks?: number;
  naive_alarms?: Record<string, SafetyNaiveAlarm>;
  supervisor?: {
    human_page_onsets?: number;
    human_pages_per_day?: number;
    maintenance_tickets?: number;
    maintenance_tickets_per_day?: number;
    do_probe_isolated_ticks?: number;
  };
  critical_episodes?: SafetyCriticalEpisodes;
}

export interface SafetyTier1Threshold {
  threshold_mg_l?: number;
  episodes_total?: number;
  supervisor_gated_replay?: {
    episodes_preempted?: number;
    preemption_rate?: number;
    mean_lead_min?: number;
  };
  preemption_ci95?: number[];
  silent_tier1_ticks?: number;
  human_pages_from_tier1?: number;
  naive_reactive_preemption_rate?: number;
}

export interface SafetyGifasHeadline {
  critical_pct_sat?: number;
  naive_page_onsets?: number;
  naive_pages_per_day?: number;
  naive_pages_inside_labeled_faults?: number;
  supervisor_page_onsets?: number;
  supervisor_pages_per_day?: number;
  supervisor_pages_inside_labeled_faults?: number;
}

export interface SafetyHeadlineBeforeAfter {
  fault_episodes_total?: number;
  fault_episodes_isolated?: number;
  fault_isolation_episode_recall?: number;
  fault_isolation_episode_recall_ci95?: number[];
  naive_fault_isolation_recall?: number;
  human_pages_per_day_test_naive_8_5?: number;
  human_pages_per_day_test_naive_7_0?: number;
  human_pages_per_day_test_supervisor?: number;
  silent_preemption_rate_supervisor?: number;
  silent_preemption_rate_naive?: number;
  critical_capture_supervisor_test?: number;
  critical_capture_naive_test?: number;
  gifas_spurious_pages_inside_faults_naive?: number;
  gifas_spurious_pages_inside_faults_supervisor?: number;
}

export interface ProductionReadinessGap {
  item: string;
  verified_offline: boolean;
  evidence?: string;
  blocks_99_9_percent_zero_false_alarm_autonomy: boolean;
  still_required?: string;
}

export interface SafetySupervisorSummary {
  experiment?: string;
  is_offline_replay?: boolean;
  disclaimer?: string;
  preore_faults?: {
    exit_no3_drift?: SafetyFaultEpisode;
    exit_depth_death?: SafetyFaultEpisode;
    combined_fault_isolation?: SafetyEpisodeRecall;
    entrance_probe_tickets?: {
      entrance_no3_tickets?: number;
      false_drift_tickets_on_entrance_probes?: number;
      total_tickets?: number;
    };
    odo_pair_false_drift_tickets?: number;
    naive_exit_no3_above_20_mg_l?: { ticks?: number; alarm_onsets?: number };
  };
  preore_oxygen?: {
    full_window?: SafetyOxygenWindow;
    test_window?: SafetyOxygenWindow;
    tier1_silent_preboost?: Record<string, SafetyTier1Threshold>;
  };
  gifas?: {
    raw_10min?: {
      outage_episodes?: SafetyEpisodeRecall & { n_episodes?: number; n_detected?: number };
      air_exposure_episodes?: SafetyEpisodeRecall & { n_episodes?: number; n_detected?: number };
      headline?: SafetyGifasHeadline;
    };
    aug_event?: {
      air_exposure_hours?: number;
      naive_60_pct_page_onsets_in_window?: number;
      supervisor_human_pages_in_window?: number;
      supervisor_first_isolation_latency_ticks?: number;
    };
  };
  headline_before_after?: SafetyHeadlineBeforeAfter;
  causal_invariance?: { passed?: boolean; max_state_diff?: number };
  production_readiness_gaps?: ProductionReadinessGap[];
  honesty_notes?: string[];
}

export interface SafetyIncidentRow {
  dataset?: string;
  incident_type?: string;
  channel?: string;
  start_utc?: string;
  end_utc?: string;
  n_ticks?: number;
  naive_detected?: boolean;
  supervisor_detected?: boolean;
  supervisor_page?: boolean;
  latency_ticks?: number | null;
  notes?: string;
}

export interface IotOpsComparison {
  mean: number;
  ci95_low: number;
  ci95_high: number;
  n?: number;
  verdict?: string;
}

export interface IotOpsAblation {
  experiment_id?: string;
  segment_rows?: number;
  segment_start_utc?: string;
  segment_end_utc?: string;
  split?: {
    test_rows?: number;
    events_in_test?: Record<string, number>;
    events_in_train?: Record<string, number>;
  };
  horizons_min?: number[];
  models?: string[];
  sensitivity_models?: string[];
  mae_mgL?: Record<string, Record<string, number>>;
  comparisons_sensor_minus_ops?: Record<string, Record<string, IotOpsComparison>>;
  is_synthetic?: boolean;
  oxygen_reconstructed?: boolean;
}

export interface PlcInterlockScenario {
  scenario: string;
  expected_state: string;
  actual_state: string;
  emergency_interlock: boolean;
  maintenance_ticket: boolean;
  voting_mode: string;
  active_trips: string[];
  suspect_probe: string | null;
  delay_ticks: number;
  ai_gated: boolean;
  passed: boolean;
}

export interface PlcInterlockVerification {
  experiment?: string;
  name?: string;
  generated_utc?: string;
  is_offline_hardware_emulation?: boolean;
  stdlib_only?: boolean;
  ai_gated?: boolean;
  disclaimer?: string;
  maintenance_switch_semantics?: string;
  scenarios_total?: number;
  scenarios_passed?: number;
  all_scenarios_passed?: boolean;
  scenarios?: PlcInterlockScenario[];
  latency_benchmark?: {
    n_ticks?: number;
    mean_ms_per_tick?: number;
    p50_ms_per_tick?: number;
    p95_ms_per_tick?: number;
    p99_ms_per_tick?: number;
    max_ms_per_tick?: number;
    target_ms_per_tick?: number;
    passed_under_1ms_p99?: boolean;
  };
  overall_passed?: boolean;
}

export interface SafetySupervisorData {
  status?: string;
  experiment?: string;
  companion_experiment?: string;
  plc_experiment?: string;
  is_offline_replay?: boolean;
  is_offline_hardware_emulation?: boolean;
  is_synthetic?: boolean;
  oxygen_reconstructed?: boolean;
  exported_utc?: string;
  summary?: SafetySupervisorSummary;
  incidents?: SafetyIncidentRow[];
  incident_count?: number;
  iot_ops_ablation?: {
    ablation?: IotOpsAblation;
    verdict_text?: string;
  };
  plc_interlock_verification?: PlcInterlockVerification | null;
  modbus_map?: ModbusMapData | null;
  production_readiness_gaps?: ProductionReadinessGap[];
}

export interface ModbusRegisterSpec {
  address: number;
  name: string;
  iec_address: string;
  data_type: string;
  scale: number;
  unit: string;
  access: string;
  description: string;
}

export interface ModbusMapData {
  standard?: string;
  stdlib_only?: boolean;
  is_offline_hardware_emulation?: boolean;
  rs485_probe_profile?: {
    reference_sensor?: string;
    protocol?: string;
    default_serial?: string;
    invalid_int16_sentinel?: number;
  };
  input_registers?: ModbusRegisterSpec[];
  holding_registers?: ModbusRegisterSpec[];
  coils?: ModbusRegisterSpec[];
}

export interface VirtualProbeGainAblationRow {
  setting: string;
  q_proc: number;
  r_meas: number;
  mean_kalman_gain: number;
  clean_test_mae_mg_l: number;
  clean_test_rmse_mg_l: number;
  ramp_1_0_mg_l_pass_through_mg_l: number;
  drift_preserved_pct: number;
}

export interface VirtualProbeDriftProfile {
  profile: string;
  kind: string;
  target_amplitude_mg_l: number;
  duration_days: number;
  directional_cusum_detected: boolean;
  directional_time_to_detect_hours: number | null;
  directional_drift_at_detect_mg_l: number | null;
  symmetric_cusum_detected: boolean;
  fixed_threshold_low_7_0_ticks: number;
  fixed_threshold_low_7_0_delta_vs_clean: number;
  fixed_threshold_high_14_0_ticks: number;
  fixed_high_14_0_detected: boolean;
}

export interface VirtualProbeData {
  status?: string;
  experiment?: string;
  name?: string;
  is_offline_replay?: boolean;
  is_injected_drift_eval?: boolean;
  exported_utc?: string;
  validation_metrics?: {
    n_rows?: number;
    ekf_mae_mg_l?: number;
    ekf_rmse_mg_l?: number;
    residual_bias_mg_l?: number;
    mean_kalman_gain?: number;
    false_drift_alarm_episodes?: number;
  };
  clean_preore_test_metrics?: {
    n_rows?: number;
    ekf_mae_mg_l?: number;
    ekf_rmse_mg_l?: number;
    residual_bias_mg_l?: number;
    residual_median_mg_l?: number;
    mean_kalman_gain?: number;
    clean_positive_drift_alarm_episodes?: number;
    clean_negative_drift_alarm_episodes?: number;
    clean_total_drift_alarm_episodes_directional?: number;
    regime_shift_note?: string;
  };
  causal_invariance?: {
    passed?: boolean;
    max_state_diff?: number;
  };
  ekf_gain_ablation?: VirtualProbeGainAblationRow[];
  injected_drift_evaluation?: {
    is_injected_drift_eval?: boolean;
    clean_baseline_low_7_0_ticks?: number;
    clean_baseline_high_14_0_ticks?: number;
    n_profiles?: number;
    directional_cusum_recall?: number;
    directional_cusum_detected_count?: number;
    directional_negative_recall?: number;
    directional_positive_recall?: number;
    symmetric_cusum_recall?: number;
    symmetric_cusum_detected_count?: number;
    fixed_high_14_0_positive_recall?: number;
    profiles?: VirtualProbeDriftProfile[];
  };
  preore_test_drops_audit?: {
    n_episodes_below_7_0?: number;
    n_ticks_below_7_0?: number;
    separates_probe_lift_from_pump_failure?: boolean;
    honest_conclusion?: string;
  };
  royer_biomass_check?: {
    is_independent_farm?: boolean;
    mae_delta_with_minus_without_mg_l?: number;
    interpretation?: string;
  };
  plc_interlock_verification?: PlcInterlockVerification | null;
  modbus_map?: ModbusMapData | null;
  figure_path?: string;
}

export interface MpcControllerMetrics {
  total_lox_kg: number;
  lox_savings_vs_pid_pct: number;
  valve_total_variation: number;
  valve_wear_reduction_vs_pid_pct: number;
  hypoxia_min_below_7_0: number;
  warning_min_below_8_5: number;
  min_do_mg_l: number;
  mean_do_mg_l: number;
  tracking_rmse_mg_l: number;
  drift_detected_tick: number | null;
  faulted_probe: string | null;
  plc_override_ticks: number;
  mean_step_ms: number;
  p99_step_ms: number;
}

export interface MpcScenarioSpec {
  name: string;
  description: string;
  probe_a_drift_mg_l: number;
  flow_drop_fraction: number;
  flow_drop_duration_min: number;
}

export interface MpcBenchmarkData {
  status?: string;
  experiment_id?: string;
  is_closed_loop_control_simulation?: boolean;
  seed?: number;
  exported_utc?: string;
  validation_calibration?: {
    conformal?: {
      n_calibration_origins?: number;
      alpha?: number;
      q_10min_mg_l?: number;
      q_30min_mg_l?: number;
      q_60min_mg_l?: number;
    };
    cusum?: {
      val_clean_rmse_mg_l?: number;
      val_max_clean_cusum?: number;
      selected_threshold_mg_l?: number;
    };
  };
  scenarios?: MpcScenarioSpec[];
  metrics?: Record<string, Record<string, MpcControllerMetrics>>;
}

export interface ExternalForecastModelMetrics {
  n_origins?: number;
  mae?: number;
  mae_ci95_low?: number;
  mae_ci95_high?: number;
  rmse?: number;
  delta_mae_P_minus_model?: number;
  delta_ci95_low?: number;
  delta_ci95_high?: number;
  coverage_80_pct?: number;
  mean_width_80?: number;
}

export interface ExternalForecastSuite {
  suite_name?: string;
  freq?: string;
  horizons_steps?: number[];
  n_series?: number;
  metrics_by_horizon?: Record<string, Record<string, ExternalForecastModelMetrics>>;
}

export interface ExternalValidationData {
  status?: string;
  experiment_id?: string;
  exported_utc?: string;
  parquet_real_rows?: number;
  parquet_synthetic_rows?: number;
  datasets_audited?: Record<
    string,
    {
      dataset_id?: string;
      doi?: string;
      license?: string;
      verdict?: string;
      included_in_real_parquet?: boolean;
      total_real_hourly_rows?: number;
      total_real_rows?: number;
      n_rows?: number;
      unique_4sensor_tuples?: number;
      note?: string;
      circularity_proof?: {
        turbidity_only_rule_accuracy?: number;
        note?: string;
      };
    }
  >;
  salmon_do_vs_feed_intake?: {
    trial_contrasts?: Record<
      string,
      {
        feed_intake_95_vs_50_pct_change?: number;
        rel_feed_95_vs_50_pct_change?: number;
        spearman_rho_do_vs_rel_feed?: number;
        spearman_p_do_vs_rel_feed?: number;
        welch_p_rel_feed_95_vs_50?: number;
      }
    >;
    pooled_fixed_effect_ols?: {
      n_tank_trials?: number;
      slope_pct_bw_day_per_mg_l_do?: number;
      se_slope?: number;
      t_stat?: number;
      p_value?: number;
      implied_delta_for_4_mg_l_drop?: number;
    };
    interpretation?: string;
  };
  causal_forecast_suites?: Record<string, ExternalForecastSuite>;
  honest_caveats?: string[];
}

export interface FishstralBundle {
  loading: boolean;
  datasetLoading: boolean;
  dataSource: DataSourceMode;
  availableFigures: string[];
  datasets: DatasetsIndex | null;
  activeDatasetId: DatasetId;
  activeDatasetMeta: DatasetEntry | null;
  setActiveDatasetId: (id: DatasetId) => void;
  aerationReplay: AerationReplayData | null;
  track2Camera: Track2CameraData | null;
  timestralOps: TimestralOpsData | null;
  conformalTrigger: ConformalTriggerData | null;
  yoloV2: YoloV2Data | null;
  safetySupervisor: SafetySupervisorData | null;
  virtualProbe: VirtualProbeData | null;
  mpcBenchmark: MpcBenchmarkData | null;
  externalValidation: ExternalValidationData | null;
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
