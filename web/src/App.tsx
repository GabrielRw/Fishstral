import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Moon, RefreshCw, SlidersHorizontal, Sun } from 'lucide-react';
import { useFishstralData } from './hooks/useFishstralData';
import {
  formatInteger,
  formatModelName,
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
} from './components/ui';
import { ForecastChart } from './components/ForecastChart';
import { AdvancedTabs, type AdvancedControlsState } from './components/AdvancedTabs';

const THEME_KEY = 'fishstral_theme';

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
  }, [data.forecast?.primary_horizon_h, data.summary?.primary_horizon_h]);

  const oxygenUnit =
    data.summary?.oxygen_unit ??
    data.metrics?.oxygen_unit ??
    data.forecast?.oxygen_unit ??
    data.audit?.oxygen_unit ??
    'pct_sat';
  const unitLabel = formatUnitLabel(oxygenUnit);

  const primaryHorizon = data.summary?.primary_horizon_h ?? data.forecast?.primary_horizon_h ?? 1;
  const primaryDecision = data.summary?.primary_decision;
  const verdict = primaryDecision?.verdict ?? (data.summary ? 'inconclusive' : 'pending');

  const bestOneHourRow = useMemo(() => {
    const rows = data.metrics?.metrics ?? [];
    const candidates = rows.filter(
      (r) =>
        r.subset_name === 'paired_sonar' &&
        r.horizon_h === primaryHorizon &&
        r.mae !== null &&
        Number.isFinite(r.mae)
    );
    if (candidates.length === 0) return null;
    candidates.sort((a, b) => (a.mae ?? Infinity) - (b.mae ?? Infinity));
    return candidates[0];
  }, [data.metrics, primaryHorizon]);

  const primarySeries = useMemo(() => {
    if (!data.forecast) return [];
    return (
      data.forecast.series_by_horizon[String(primaryHorizon)] ??
      data.forecast.series_by_horizon['1'] ??
      []
    );
  }, [data.forecast, primaryHorizon]);

  const pairedHours =
    data.audit?.paired_oxygen_and_sonar_hours ?? data.summary?.paired_oxygen_and_sonar_hours ?? null;
  const observedHours =
    data.audit?.observed_oxygen_hours ?? data.summary?.observed_oxygen_hours ?? null;
  const pairedPct =
    pairedHours !== null && observedHours !== null && observedHours > 0
      ? (pairedHours / observedHours) * 100
      : null;

  const headline = useMemo(() => {
    if (data.summary?.headline) return data.summary.headline;
    if (!data.summary) return 'Waiting for rolling origin forecast evaluation outputs.';
    if (verdict === 'positive') {
      return 'Fish school behavior improves dissolved oxygen forecasts.';
    }
    if (verdict === 'negative') {
      return 'Fish school behavior increases oxygen forecast error on the test split.';
    }
    return 'Fish school behavior shows inconclusive impact on oxygen forecasts.';
  }, [data.summary, verdict]);

  const nextStep = useMemo(() => {
    if (data.summary?.next_step) return data.summary.next_step;
    if (verdict === 'positive') {
      return 'For a French trout farm pilot, retain sensor monitoring as the anchor and trial synchronized acoustic depth inputs in shadow mode across at least one full season.';
    }
    if (verdict === 'negative') {
      return 'For a French trout farm pilot, deploy sensor only oxygen forecasting first and diagnose sonar alignment, lag, and missingness before adding behavior inputs.';
    }
    return 'For a French trout farm pilot, rely on calibrated dissolved oxygen probes as the primary safety layer while gathering longer continuous behavior logs covering more low oxygen events.';
  }, [data.summary, verdict]);

  const statusBadge =
    data.dataSource === 'api'
      ? { variant: 'success' as const, label: 'Live API' }
      : data.dataSource === 'static'
      ? { variant: 'teal' as const, label: 'Static export' }
      : { variant: 'default' as const, label: 'Awaiting forecast' };

  const updateControl = <K extends keyof AdvancedControlsState>(key: K, value: boolean) => {
    setControls((prev) => ({ ...prev, [key]: value }));
  };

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
      </header>

      <main className="mx-auto max-w-[1200px] space-y-6 px-4 py-8 sm:px-6">
        {/* Verdict Hero Card */}
        <Card className="space-y-4 p-6 sm:p-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Badge variant={verdictBadgeVariant(verdict)}>
                {formatVerdictLabel(verdict)}
              </Badge>
              <Badge variant="default">
                {`${primaryHorizon} hour primary horizon`}
              </Badge>
              {data.audit?.sites?.[0] ? (
                <Badge variant="teal">{`Site: ${data.audit.sites[0]}`}</Badge>
              ) : null}
            </div>
            <Button
              variant="ghost"
              size="sm"
              icon={<RefreshCw className="h-3.5 w-3.5" />}
              loading={data.loading}
              onClick={data.refresh}
            >
              Refresh data
            </Button>
          </div>

          <h1 className="max-w-[780px] text-[28px] font-medium leading-[1.16] tracking-[-0.025em] text-[var(--ink-primary)] sm:text-[34px]">
            {headline}
          </h1>

          <p className="max-w-[760px] text-[15px] leading-[1.55] text-[var(--ink-secondary)]">
            {primaryDecision && primaryDecision.delta_mae !== null && primaryDecision.delta_mae !== undefined
              ? `Paired sonar difference (T1 minus T2): ${formatSigned(primaryDecision.delta_mae, 3)} ${unitLabel} with 95% block bootstrap interval from ${formatSigned(primaryDecision.ci_low, 3)} to ${formatSigned(primaryDecision.ci_high, 3)}. ${formatVerdictReason(primaryDecision.verdict_reason)}`
              : 'Real GIFAS sensor and sonar records and BoostCompTrack vision results are evaluated separately. Forecast metrics populate automatically as soon as export JSON files land.'}
          </p>

          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-4 py-3 text-[13.5px] leading-relaxed text-[var(--ink-primary)]">
            <span className="font-medium">Next step for a French trout farm: </span>
            <span className="text-[var(--ink-secondary)]">{nextStep}</span>
          </div>
        </Card>

        {/* Three tabular KPI cards */}
        <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Card className="space-y-2">
            <p className="text-[12px] font-medium text-[var(--ink-muted)]">
              {`Best ${primaryHorizon} hour error (MAE)`}
            </p>
            <p className="text-[30px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
              {bestOneHourRow ? formatNumber(bestOneHourRow.mae, 3) : 'n/a'}
            </p>
            <p className="text-[12.5px] text-[var(--ink-secondary)]">
              {bestOneHourRow
                ? `${formatModelName(bestOneHourRow.model_id)} (${unitLabel})`
                : `Awaiting benchmark output (${unitLabel})`}
            </p>
          </Card>

          <Card className="space-y-2">
            <p className="text-[12px] font-medium text-[var(--ink-muted)]">
              Behavior difference (T1 minus T2)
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
              {formatSigned(primaryDecision?.delta_mae, 3)}
            </p>
            <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
              {primaryDecision?.ci_low !== null && primaryDecision?.ci_low !== undefined
                ? `95% CI: ${formatSigned(primaryDecision.ci_low, 3)} to ${formatSigned(primaryDecision.ci_high, 3)}`
                : 'Positive values favor behavior informed T2'}
            </p>
          </Card>

          <Card className="flex items-center justify-between gap-4">
            <div className="space-y-2">
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                Paired sonar coverage
              </p>
              <p className="text-[30px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                {pairedPct !== null ? `${formatNumber(pairedPct, 1)}%` : 'n/a'}
              </p>
              <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
                {pairedHours !== null && observedHours !== null
                  ? `${formatInteger(pairedHours)} of ${formatInteger(observedHours)} oxygen hours`
                  : 'Awaiting audit export'}
              </p>
            </div>
            <ProgressRing
              value={pairedHours ?? 0}
              max={Math.max(1, observedHours ?? 1)}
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
                  Test split forecast preview.
                </h2>
                <span className="text-[12.5px] text-[var(--ink-muted)]">
                  Observed oxygen, sensor only (T1), and behavior informed (T2)
                </span>
              </div>

              {primarySeries.length > 0 ? (
                <ForecastChart
                  points={primarySeries}
                  oxygenUnit={oxygenUnit}
                  horizonH={primaryHorizon}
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
                  Explore diagnostics, audit, and vision checks.
                </h3>
                <p className="text-[13px] text-[var(--ink-secondary)]">
                  Switch on Advanced mode for quantile uncertainty bands, fish depth overlays, baseline models, missing sonar diagnostics, and BoostCompTrack vision results.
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
                  description="Show T2 p10 to p90 translucent interval ribbon"
                />
                <Switch
                  checked={controls.showDepthOverlay}
                  onChange={(v) => updateControl('showDepthOverlay', v)}
                  label="Fish school depth overlay"
                  description="Plot weighted school depth on inverted right axis"
                />
                <Switch
                  checked={controls.showBaselines}
                  onChange={(v) => updateControl('showBaselines', v)}
                  label="Baseline models"
                  description="Overlay Persistence, Seasonal, XGBoost X and X+"
                />
                <Switch
                  checked={controls.showDelayed}
                  onChange={(v) => updateControl('showDelayed', v)}
                  label="Delayed behavior check"
                  description="Include one hour delayed covariates in table and plot"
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
            Fishstral research studio. Real data from GIFAS Zenodo 5870744 and BoostCompTrack Zenodo 16880877 (CC BY 4.0).
          </span>
          <span className="font-mono tabular-nums">
            mistralai/Timestral-5M
          </span>
        </div>
      </footer>
    </div>
  );
}
