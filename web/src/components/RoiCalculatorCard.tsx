import { useMemo, useState } from 'react';
import { Calculator, ExternalLink } from 'lucide-react';
import { Alert, Badge, Card } from './ui';

const RATE_CONSERVATIVE = 0.0604;
const RATE_NOMINAL_2OO3 = 0.0692;
const RATE_DRIFT_UPSIDE = 0.2831;

function formatEur(value: number): string {
  return `${Math.round(value).toLocaleString('en-US')} EUR`;
}

function formatNetAndPayback(
  savings: number,
  annualSoftwareCost: number,
  rate: number
): string {
  const net = savings - annualSoftwareCost;
  if (savings >= annualSoftwareCost && savings > 0) {
    const paybackMo = (annualSoftwareCost / savings) * 12;
    return `Net +${formatEur(net)} / yr (${paybackMo.toFixed(1)} mo payback)`;
  }
  const breakEvenLox = Math.ceil(annualSoftwareCost / rate);
  return `Net -${formatEur(Math.abs(net))} / yr on normal weeks (breaks even above ${formatEur(breakEvenLox)}/yr LOX or 1 drift catch)`;
}

export function RoiCalculatorCard() {
  const [raceways, setRaceways] = useState<number>(8);
  const [tonnageYr, setTonnageYr] = useState<number>(300);
  const [loxSpendYr, setLoxSpendYr] = useState<number>(60000);
  const [monthlyFeeEur, setMonthlyFeeEur] = useState<number>(250);

  const metrics = useMemo(() => {
    const annualSoftwareCost = monthlyFeeEur * 12;
    const conservativeSavings = loxSpendYr * RATE_CONSERVATIVE;
    const nominalSavings = loxSpendYr * RATE_NOMINAL_2OO3;
    const driftUpsideSavings = loxSpendYr * RATE_DRIFT_UPSIDE;
    const loxPerTonne = tonnageYr > 0 ? loxSpendYr / tonnageYr : 0;
    const spendPerRaceway = raceways > 0 ? loxSpendYr / raceways : 0;

    return {
      annualSoftwareCost,
      conservativeSavings,
      nominalSavings,
      driftUpsideSavings,
      conservativeSummary: formatNetAndPayback(
        conservativeSavings,
        annualSoftwareCost,
        RATE_CONSERVATIVE
      ),
      nominalSummary: formatNetAndPayback(
        nominalSavings,
        annualSoftwareCost,
        RATE_NOMINAL_2OO3
      ),
      loxPerTonne,
      spendPerRaceway,
    };
  }, [raceways, tonnageYr, loxSpendYr, monthlyFeeEur]);

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Calculator className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Farm ROI estimator (EXP 017 simulation rates).
            </h3>
          </div>
          <p className="text-[13px] text-[var(--ink-secondary)]">
            Interactive calculator applying verified closed loop simulation savings to your raceway oxygen budget. Adjust inputs to inspect payback ranges before starting a shadow pilot.
          </p>
        </div>
        <Badge variant="brand" className="max-w-full whitespace-normal sm:whitespace-nowrap">
          Simulation estimate: verify on site during 60 day shadow pilot
        </Badge>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <label className="space-y-2 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <div className="flex items-center justify-between text-[12px]">
            <span className="font-medium text-[var(--ink-secondary)]">Active raceways</span>
            <span className="font-mono font-medium tabular-nums text-[var(--ink-primary)]">
              {raceways}
            </span>
          </div>
          <input
            type="range"
            min={1}
            max={24}
            step={1}
            value={raceways}
            onChange={(e) => setRaceways(Number(e.target.value))}
            className="w-full accent-[#FA500F]"
          />
          <div className="flex justify-between text-[10.5px] text-[var(--ink-muted)] tabular-nums">
            <span>1</span>
            <span>{`${formatEur(metrics.spendPerRaceway)} per raceway`}</span>
            <span>24</span>
          </div>
        </label>

        <label className="space-y-2 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <div className="flex items-center justify-between text-[12px]">
            <span className="font-medium text-[var(--ink-secondary)]">Trout production</span>
            <span className="font-mono font-medium tabular-nums text-[var(--ink-primary)]">
              {`${tonnageYr.toLocaleString('en-US')} t/yr`}
            </span>
          </div>
          <input
            type="range"
            min={20}
            max={1000}
            step={10}
            value={tonnageYr}
            onChange={(e) => setTonnageYr(Number(e.target.value))}
            className="w-full accent-[#FA500F]"
          />
          <div className="flex justify-between text-[10.5px] text-[var(--ink-muted)] tabular-nums">
            <span>20 t</span>
            <span>{`${formatEur(metrics.loxPerTonne)} LOX/t`}</span>
            <span>1,000 t</span>
          </div>
        </label>

        <label className="space-y-2 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <div className="flex items-center justify-between text-[12px]">
            <span className="font-medium text-[var(--ink-secondary)]">Annual LOX spend</span>
            <span className="font-mono font-medium tabular-nums text-[var(--ink-primary)]">
              {formatEur(loxSpendYr)}
            </span>
          </div>
          <input
            type="range"
            min={5000}
            max={200000}
            step={5000}
            value={loxSpendYr}
            onChange={(e) => setLoxSpendYr(Number(e.target.value))}
            className="w-full accent-[#FA500F]"
          />
          <div className="flex justify-between text-[10.5px] text-[var(--ink-muted)] tabular-nums">
            <span>5,000 EUR</span>
            <span>200,000 EUR</span>
          </div>
        </label>

        <label className="space-y-2 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <div className="flex items-center justify-between text-[12px]">
            <span className="font-medium text-[var(--ink-secondary)]">Monthly fee</span>
            <span className="font-mono font-medium tabular-nums text-[var(--ink-primary)]">
              {`${monthlyFeeEur.toLocaleString('en-US')} EUR/mo`}
            </span>
          </div>
          <input
            type="range"
            min={100}
            max={1000}
            step={50}
            value={monthlyFeeEur}
            onChange={(e) => setMonthlyFeeEur(Number(e.target.value))}
            className="w-full accent-[#FA500F]"
          />
          <div className="flex justify-between text-[10.5px] text-[var(--ink-muted)] tabular-nums">
            <span>100 EUR</span>
            <span>{`${formatEur(metrics.annualSoftwareCost)}/yr`}</span>
            <span>1,000 EUR</span>
          </div>
        </label>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-4">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            Conservative (6.04%, single probe)
          </p>
          <p className="mt-1.5 text-[22px] font-medium tabular-nums text-[var(--ink-primary)]">
            {formatEur(metrics.conservativeSavings)}
          </p>
          <p className="mt-0.5 text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {metrics.conservativeSummary}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-4">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            Nominal 2oo3 (6.92%, virtual probe)
          </p>
          <p className="mt-1.5 text-[22px] font-medium tabular-nums text-[var(--teal-text)]">
            {formatEur(metrics.nominalSavings)}
          </p>
          <p className="mt-0.5 text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {metrics.nominalSummary}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-4">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            Drift protection upside (28.31%)
          </p>
          <p className="mt-1.5 text-[22px] font-medium tabular-nums text-[#FA500F]">
            {formatEur(metrics.driftUpsideSavings)}
          </p>
          <p className="mt-0.5 text-[11.5px] text-[var(--ink-secondary)]">
            During negative biofouling drift windows
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-4">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            EXP 018 feed intake context
          </p>
          <p className="mt-1.5 text-[22px] font-medium tabular-nums text-[var(--ink-primary)]">
            +8.89% to +12.36%
          </p>
          <p className="mt-0.5 text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            Higher DO vs DO50% in salmon trials (p = 0.00115)
          </p>
        </div>
      </div>

      <Alert variant="warning" title="Honest simulation caveat.">
        All euro savings and payback periods above are derived from closed loop simulation rates
        (EXP 017, where tuned PID with feedforward still held tighter nominal RMSE) and are not
        guaranteed commercial outcomes. Verify actual farm LOX usage and alarm rates during a
        zero risk 60 day read only shadow pilot.
      </Alert>

      <div className="flex flex-wrap items-center justify-between gap-3 pt-1 text-[12.5px]">
        <span className="text-[var(--ink-muted)]">
          Software licensed under Apache 2.0. Hardware safety interlocks remain independent.
        </span>
        <a
          href="https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 font-medium text-[#FA500F] hover:underline"
        >
          Request a 60 day read only shadow pilot
          <ExternalLink className="h-3.5 w-3.5" />
        </a>
      </div>
    </Card>
  );
}
