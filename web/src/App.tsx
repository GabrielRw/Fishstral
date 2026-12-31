import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Moon, RefreshCw, SlidersHorizontal, Sun } from 'lucide-react';
import { useFishstralData } from './hooks/useFishstralData';
import type { DatasetId } from './lib/types';
import {
  formatComparisonLabel,
  formatDatasetShortLabel,
  formatDecimalsForUnit,
  formatInteger,
  formatModelName,
  formatModelShort,
  formatNumber,
  formatSigned,
  formatUnitLabel,
  formatVerdictLabel,
  formatVerdictReason,
} from './lib/format';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  FireRampBar,
  MistralLogo,
  ProgressRing,
  Switch,
  Tabs,
} from './components/ui';
import { ForecastChart } from './components/ForecastChart';
import { AdvancedTabs, type AdvancedControlsState } from './components/AdvancedTabs';

const THEME_KEY = 'fishstral_theme';
const DATASET_OPTIONS: DatasetId[] = ['gifas', 'preore', 'royer'];

function verdictBadgeVariant(verdict: string | null | undefined) {
  const lower = (verdict ?? '').toLowerCase();
  if (lower === 'positive') return 'success' as const;
  if (lower === 'negative') return 'error' as const;
  if (lower === 'inconclusive') return 'new' as const;
  return 'default' as const;
}

export default function App() {
  const data = useFishstralData();
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return window.localStorage.getItem(THEME_KEY) === 'dark';
  });
  const [advancedMode, setAdvancedMode] = useState(false);
  const [selectedHorizon, setSelectedHorizon] = useState(1);
  const [controls, setControls] = useState<AdvancedControlsState>({
    showQuantiles: true,
    showDepthOverlay: false,
    showBaselines: false,
    showDelayed: false,
    showEarlyWarning: true,
  });

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.setAttribute('data-theme', 'dark');
      window.localStorage.setItem(THEME_KEY, 'dark');
    } else {
      root.removeAttribute('data-theme');
      window.localStorage.setItem(THEME_KEY, 'light');
    }
  }, [darkMode]);

  useEffect(() => {
    const preferred =
      data.forecast?.primary_horizon_h ?? data.summary?.primary_horizon_h ?? 1;
    if (preferred && Number.isFinite(preferred)) {
      setSelectedHorizon(preferred);
    }
  }, [data.activeDatasetId, data.forecast?.primary_horizon_h, data.summary?.primary_horizon_h]);

  const hasSonarBehavior = Boolean(
    data.activeDatasetMeta?.has_sonar_behavior ?? data.activeDatasetId === 'gifas'
  );
  const hasDelayedModel = useMemo(() => {
    return (data.metrics?.metrics ?? []).some((r) => r.model_id.includes('lag1'));
  }, [data.metrics?.metrics]);

  useEffect(() => {
    if (!hasSonarBehavior && controls.showDepthOverlay) {
      setControls((prev) => ({ ...prev, showDepthOverlay: false }));
    }
    if (!hasDelayedModel && controls.showDelayed) {
      setControls((prev) => ({ ...prev, showDelayed: false }));
    }
  }, [hasSonarBehavior, hasDelayedModel, controls.showDepthOverlay, controls.showDelayed]);

  const oxygenUnit =
    data.summary?.oxygen_unit ??
    data.metrics?.oxygen_unit ??
    data.forecast?.oxygen_unit ??
    data.audit?.oxygen_unit ??
    (data.activeDatasetId === 'gifas' ? 'pct_sat' : 'mg/L');
  const unitLabel = formatUnitLabel(oxygenUnit);
  const dec = formatDecimalsForUnit(oxygenUnit);

  const primaryHorizon =
    data.summary?.primary_horizon_h ?? data.forecast?.primary_horizon_h ?? 1;
  const primaryDecision = data.summary?.primary_decision;
  const verdict = primaryDecision?.verdict ?? (data.summary ? 'inconclusive' : 'pending');

  const bestOneHourRow = useMemo(() => {
    const rows = data.metrics?.metrics ?? [];
    const targetSubset = hasSonarBehavior ? 'paired_sonar' : 'sensor_all_hours';
    const candidates = rows.filter(
      (r) =>
        r.subset_name === targetSubset &&
        r.horizon_h === primaryHorizon &&
        r.mae !== null &&
        Number.isFinite(r.mae)
    );
    if (candidates.length === 0) return null;
    candidates.sort((a, b) => (a.mae ?? Infinity) - (b.mae ?? Infinity));
    return candidates[0];
  }, [data.metrics, primaryHorizon, hasSonarBehavior]);

  const secondaryComparison = useMemo(() => {
    const comps = data.metrics?.comparisons ?? [];
    if (hasSonarBehavior) {
      return comps.find((c) => c.horizon_h === 1 && c.comparison === 'X_minus_X_res') ?? null;
    }
    return (
      comps.find((c) => c.horizon_h === 1 && c.comparison === 'T0_28M_minus_T1_28M') ??
      comps.find((c) => c.horizon_h === 1 && c.comparison === 'T0_minus_T1') ??
      null
    );
  }, [data.metrics?.comparisons, hasSonarBehavior]);

  const bestModelId =
    data.summary?.best_model_primary_horizon ??
    bestOneHourRow?.model_id ??
    data.activeDatasetMeta?.best_model_1h ??
    (hasSonarBehavior ? 'T2_28M' : 'T1_28M');
  const referenceModelId = hasSonarBehavior ? 'T1' : 'P';

  const primarySeries = useMemo(() => {
    if (!data.forecast) return [];
    return (
      data.forecast.series_by_horizon[String(primaryHorizon)] ??
      data.forecast.series_by_horizon['1'] ??
      []
    );
  }, [data.forecast, primaryHorizon]);

  const pairedHours =
    data.audit?.paired_oxygen_and_sonar_hours ??
    data.summary?.paired_oxygen_and_sonar_hours ??
    null;
  const observedHours =
    data.audit?.observed_oxygen_hours ?? data.summary?.observed_oxygen_hours ?? null;
  const totalRows = data.audit?.total_rows ?? data.summary?.total_hours ?? null;

  const coverageValue = hasSonarBehavior ? pairedHours ?? 0 : observedHours ?? 0;
  const coverageMax = hasSonarBehavior
    ? Math.max(1, observedHours ?? 1)
    : Math.max(1, totalRows ?? 1);
  const coveragePct =
    coverageMax > 0 ? (coverageValue / coverageMax) * 100 : null;

  const headline = useMemo(() => {
    if (data.summary?.headline) return data.summary.headline;
    if (data.activeDatasetMeta?.headline) return data.activeDatasetMeta.headline;
    if (!data.summary) return 'Waiting for rolling origin forecast evaluation outputs.';
    return 'Oxygen forecast benchmark evaluation ready.';
  }, [data.summary, data.activeDatasetMeta]);

  const nextStep = useMemo(() => {
    if (data.summary?.next_step) return data.summary.next_step;
    if (data.activeDatasetId === 'preore') {
      return 'Use calibrated inlet and outlet oxygen probes alongside Timestral 28M in shadow mode across a full French trout raceway season before testing camera behavior covariates.';
    }
    if (data.activeDatasetId === 'royer') {
      return 'Treat Royer as a Campaign 1 validation slice of Preore rather than an independent site; deploy higher frequency logging to capture short single hour oxygen shocks.';
    }
    return 'Execute the pre registered French rainbow trout raceway passive pilot protocol to gather paired multi zone oxygen, flow, feeding, and calibrated camera behavior.';
  }, [data.summary, data.activeDatasetId]);

  const statusBadge =
    data.dataSource === 'api'
      ? { variant: 'success' as const, label: 'Live API' }
      : data.dataSource === 'static'
      ? { variant: 'teal' as const, label: 'Static export' }
      : { variant: 'default' as const, label: 'Awaiting forecast' };

  const updateControl = <K extends keyof AdvancedControlsState>(key: K, value: boolean) => {
    setControls((prev) => ({ ...prev, [key]: value }));
  };

  const isNonIndependent = data.activeDatasetMeta?.independent_site === false;

  return (
    <div className="min-h-screen bg-[var(--bg-ground)] text-[var(--ink-primary)] transition-colors duration-150">
      {/* Top brand fire ramp strip */}
      <FireRampBar variant="blocks" height={4} />

      {/* Top chrome header */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-light)] bg-[var(--bg-canvas)]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <MistralLogo variant="fire" size={26} />
            <div className="flex items-baseline gap-2.5">
              <span className="text-[17px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                Fishstral.
              </span>
              <span className="hidden text-[12.5px] text-[var(--ink-muted)] sm:inline">
                Oxygen forecasting studio
              </span>
            </div>
            <Badge variant={statusBadge.variant}>{statusBadge.label}</Badge>
          </div>

          <div className="flex items-center gap-5">
            <div className="flex items-center gap-2">
              <span className="text-[12.5px] font-medium text-[var(--ink-secondary)]">
                {advancedMode ? 'Advanced mode' : 'Simple mode'}
              </span>
              <Switch
                checked={advancedMode}
                onChange={setAdvancedMode}
                ariaLabel="Toggle advanced mode"
                color="brand"
              />
            </div>

            <div className="h-4 w-px bg-[var(--border-light)]" aria-hidden="true" />

            <div className="flex items-center gap-1.5">
              <Sun className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
              <Switch
                checked={darkMode}
                onChange={setDarkMode}
                ariaLabel="Toggle dark theme"
                color="green"
              />
              <Moon className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
            </div>
          </div>
        </div>

        {/* Sleek Dataset selector sub bar */}
        <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-soft)]/60">
          <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-3 px-4 py-2 sm:px-6">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-[11.5px] font-medium uppercase tracking-[0.04em] text-[var(--ink-muted)]">
                Dataset
              </span>
              <Tabs
                variant="pill"
                activeId={data.activeDatasetId}
                onChange={(id) => data.setActiveDatasetId(id)}
                items={DATASET_OPTIONS.map((id) => ({
                  id,
                  label: formatDatasetShortLabel(id),
                }))}
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {isNonIndependent ? (
                <Badge variant="new">Strict 696h subset of Preore C1 (not independent)</Badge>
              ) : null}
              {data.activeDatasetMeta?.source_doi ? (
                <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                  {`DOI ${data.activeDatasetMeta.source_doi}`}
                </span>
              ) : null}
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1200px] space-y-6 px-4 py-8 sm:px-6">
        {/* Verdict Hero Card */}
        <Card className="space-y-4 p-6 sm:p-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant={verdictBadgeVariant(verdict)}>
                {formatVerdictLabel(verdict)}
              </Badge>
              <Badge variant="default">
                {`${primaryHorizon} hour primary horizon`}
              </Badge>
              {data.audit?.sites?.[0] ? (
                <Badge variant="teal">{`Site: ${data.audit.sites[0]}`}</Badge>
              ) : null}
              <Badge variant="default">{unitLabel}</Badge>
              {isNonIndependent ? (
                <Badge variant="new">Non independent subset</Badge>
              ) : null}
            </div>
            <Button
              variant="ghost"
              size="sm"
              icon={<RefreshCw className="h-3.5 w-3.5" />}
              loading={data.loading || data.datasetLoading}
              onClick={data.refresh}
            >
              Refresh data
            </Button>
          </div>

          <h1 className="max-w-[820px] text-[26px] font-medium leading-[1.18] tracking-[-0.025em] text-[var(--ink-primary)] sm:text-[32px]">
            {headline}
          </h1>

          <p className="max-w-[780px] text-[15px] leading-[1.55] text-[var(--ink-secondary)]">
            {primaryDecision &&
            primaryDecision.delta_mae !== null &&
            primaryDecision.delta_mae !== undefined
              ? `Primary comparison (${formatComparisonLabel(primaryDecision)}): ${formatSigned(
                  primaryDecision.delta_mae,
                  dec
                )} ${unitLabel} with 95% block bootstrap interval from ${formatSigned(
                  primaryDecision.ci_low,
                  dec
                )} to ${formatSigned(primaryDecision.ci_high, dec)}. ${formatVerdictReason(
                  primaryDecision.verdict_reason
                )}`
              : 'Real sensor records and BoostCompTrack vision results are evaluated separately. Select any dataset above to inspect forecasts and audits.'}
          </p>

          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-4 py-3 text-[13.5px] leading-relaxed text-[var(--ink-primary)]">
            <span className="font-medium">Next step for a French trout farm: </span>
            <span className="text-[var(--ink-secondary)]">{nextStep}</span>
          </div>
        </Card>

        {/* Three tabular KPI cards */}
        <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Card className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                {`Best ${primaryHorizon} hour error (MAE)`}
              </p>
              <Badge variant="brand">{formatModelShort(bestModelId)}</Badge>
            </div>
            <p className="text-[30px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
              {bestOneHourRow ? formatNumber(bestOneHourRow.mae, dec) : 'n/a'}
            </p>
            <p className="text-[12.5px] text-[var(--ink-secondary)]">
              {bestOneHourRow
                ? `${formatModelName(bestOneHourRow.model_id)} (${unitLabel})`
                : `Awaiting benchmark output (${unitLabel})`}
            </p>
          </Card>

          <Card className="space-y-2">
            <p className="text-[12px] font-medium text-[var(--ink-muted)]">
              {primaryDecision
                ? `Key comparison (${formatComparisonLabel(primaryDecision)})`
                : 'Key paired comparison'}
            </p>
            <p
              className={`text-[30px] font-medium tracking-[-0.02em] tabular-nums ${
                primaryDecision?.delta_mae !== null && primaryDecision?.delta_mae !== undefined
                  ? primaryDecision.delta_mae > 0
                    ? 'text-[var(--teal-text)]'
                    : primaryDecision.delta_mae < 0
                    ? 'text-[var(--error-text)]'
                    : 'text-[var(--ink-primary)]'
                  : 'text-[var(--ink-primary)]'
              }`}
            >
              {formatSigned(primaryDecision?.delta_mae, dec)}
            </p>
            <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
              {secondaryComparison && secondaryComparison.delta_mae !== null
                ? `${formatComparisonLabel(secondaryComparison)}: ${formatSigned(
                    secondaryComparison.delta_mae,
                    dec
                  )} ${unitLabel}`
                : primaryDecision?.ci_low !== null && primaryDecision?.ci_low !== undefined
                ? `95% CI: ${formatSigned(primaryDecision.ci_low, dec)} to ${formatSigned(
                    primaryDecision.ci_high,
                    dec
                  )}`
                : 'Positive values favor the second model'}
            </p>
          </Card>

          <Card className="flex items-center justify-between gap-4">
            <div className="space-y-2">
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                {hasSonarBehavior ? 'Paired sonar coverage' : 'Observed oxygen coverage'}
              </p>
              <p className="text-[30px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                {coveragePct !== null ? `${formatNumber(coveragePct, 1)}%` : 'n/a'}
              </p>
              <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
                {hasSonarBehavior
                  ? pairedHours !== null && observedHours !== null
                    ? `${formatInteger(pairedHours)} of ${formatInteger(observedHours)} oxygen hours`
                    : 'Awaiting audit export'
                  : observedHours !== null && totalRows !== null
                  ? `${formatInteger(observedHours)} of ${formatInteger(totalRows)} timeline hours`
                  : 'Awaiting audit export'}
              </p>
            </div>
            <ProgressRing
              value={coverageValue}
              max={coverageMax}
              size={52}
              strokeWidth={4.5}
              color="#FA500F"
            />
          </Card>
        </section>

        {/* Simple Mode vs Advanced Mode */}
        {!advancedMode ? (
          <div className="space-y-6">
            <Card className="space-y-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-[20px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                  {`Test split forecast preview (${formatDatasetShortLabel(data.activeDatasetId)}).`}
                </h2>
                <span className="text-[12.5px] text-[var(--ink-muted)]">
                  {`Observed oxygen, ${formatModelShort(referenceModelId)}, and ${formatModelShort(bestModelId)}`}
                </span>
              </div>

              {primarySeries.length > 0 ? (
                <ForecastChart
                  points={primarySeries}
                  oxygenUnit={oxygenUnit}
                  horizonH={primaryHorizon}
                  referenceModelId={referenceModelId}
                  bestModelId={bestModelId}
                  hasSonarBehavior={hasSonarBehavior}
                />
              ) : (
                <EmptyState
                  title="Waiting for exported forecast series."
                  description="Audit figures and vision benchmark results are ready. Toggle Advanced mode to explore them while the forecast benchmark finishes."
                  action={
                    <Button variant="secondary" size="sm" onClick={() => setAdvancedMode(true)}>
                      Open Advanced mode
                    </Button>
                  }
                />
              )}
            </Card>

            <Card variant="warm" className="flex flex-wrap items-center justify-between gap-4">
              <div className="space-y-1">
                <h3 className="text-[16px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Explore diagnostics, vision upgrades, and the pilot protocol.
                </h3>
                <p className="text-[13px] text-[var(--ink-secondary)]">
                  Switch on Advanced mode for quantile uncertainty bands, 16 model comparisons, early warning benchmarks, YOLOv8n plus ByteTrack metrics, and the French trout raceway protocol.
                </p>
              </div>
              <Button
                variant="brand"
                size="md"
                icon={<ArrowRight className="h-4 w-4" />}
                onClick={() => setAdvancedMode(true)}
              >
                Enable Advanced mode
              </Button>
            </Card>
          </div>
        ) : (
          <div className="space-y-6">
            {/* Dedicated Advanced Controls card */}
            <Card className="space-y-4">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4 text-[#FA500F]" />
                <h2 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Advanced controls.
                </h2>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <Switch
                  checked={controls.showQuantiles}
                  onChange={(v) => updateControl('showQuantiles', v)}
                  label="Quantile uncertainty bands"
                  description="Show best Timestral p10 to p90 interval ribbon"
                />
                <Switch
                  checked={hasSonarBehavior && controls.showDepthOverlay}
                  disabled={!hasSonarBehavior}
                  onChange={(v) => updateControl('showDepthOverlay', v)}
                  label="Fish school depth overlay"
                  description={
                    hasSonarBehavior
                      ? 'Plot weighted school depth on inverted right axis'
                      : 'Unavailable (this dataset has no sonar stream)'
                  }
                />
                <Switch
                  checked={controls.showBaselines}
                  onChange={(v) => updateControl('showBaselines', v)}
                  label="Baseline models"
                  description="Overlay OLS, residual XGBoost, AquaPatch, P, and S"
                />
                <Switch
                  checked={hasDelayedModel && controls.showDelayed}
                  disabled={!hasDelayedModel}
                  onChange={(v) => updateControl('showDelayed', v)}
                  label="Delayed behavior check"
                  description={
                    hasDelayedModel
                      ? 'Include one hour delayed covariates in table and plot'
                      : 'Unavailable (no delayed behavior model on this site)'
                  }
                />
                <Switch
                  checked={controls.showEarlyWarning}
                  onChange={(v) => updateControl('showEarlyWarning', v)}
                  label="Early warning overlay"
                  description="Highlight declared low oxygen alert threshold"
                />
              </div>
            </Card>

            <AdvancedTabs
              activeDatasetId={data.activeDatasetId}
              activeDatasetMeta={data.activeDatasetMeta}
              datasetsIndex={data.datasets}
              pilotProtocol={data.pilotProtocol}
              summary={data.summary}
              metrics={data.metrics}
              forecast={data.forecast}
              audit={data.audit}
              vision={data.vision}
              provenance={data.provenance}
              controls={controls}
              selectedHorizon={selectedHorizon}
              onSelectHorizon={setSelectedHorizon}
              figureUrl={data.figureUrl}
            />
          </div>
        )}
      </main>

      <footer className="mt-12 border-t border-[var(--border-light)] bg-[var(--bg-canvas)]">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-3 px-4 py-5 text-[12px] text-[var(--ink-muted)] sm:px-6">
          <span>
            Fishstral research studio. Real data from GIFAS 5870744, Preore 5907365, Royer 7309038, and BoostCompTrack 16880877 (CC BY 4.0).
          </span>
          <span className="font-mono tabular-nums">
            Timestral 5M and Timestral 28M
          </span>
        </div>
      </footer>
    </div>
  );
}
