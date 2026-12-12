// Response shapes of the GRID-OS API as used by the dashboard. `null` appears in traces where the simulation produced NaN/inf.
export type Num = number | null;

export interface Health {
  status: string; version: string; kem: string; pqc_active: boolean;
  operation_mode?: "SHADOW_READONLY" | "ADVISORY" | "CLOSED_LOOP";
  operation_banner?: string;
  hardware_interlock_verified?: boolean;
  edition_profile?: { edition: string; full_workbench: boolean; modules: string[]; locked: string[] };
}
export interface SyntheticInertia { t: number[]; f_off: number[]; f_on: number[]; nadir_off: number; nadir_on: number; rocof_off: number; rocof_on: number }
export interface NetworkDown { t: number[]; f: number[]; blackout_avoided: boolean; nadir: number; final: number; ufls: unknown[] }
export interface BlackStart { t: number[]; load: number[]; f: number[]; completed: boolean; duration_s: number; events: unknown[] }
export interface Route { path: string[]; sent: number }
export interface AreaImport { import_mw: number; f_nom: number }
export interface CrossBorder { routes: Route[]; areas: Record<string, AreaImport>; loss_mw: number; avoided_t: number; carbon_txs_on_ledger: number; chain_ok: boolean }
export interface CyberAttack {
  forger: string; liar: string; detected_at_s: Record<string, number | undefined>; wrongly_quarantined: string[]; connectivity: number;
  partition: { converged_after_heal: boolean; links_cut: number; diverged_during_split: boolean; txs_reconciled: number };
  stats: { sent: number; dropped: number; rejected: number };
}
export interface SandboxRow { code: string; f_nom: number; nadir_hz: number; max_dev_hz: number; max_rocof: number; pct_in_band: number; compliant: boolean; violations: string[] }
export interface CoupledRun { t: number[]; f0: number[]; f1: number[]; events: [number, string, string][]; lost_load_mw: number; energized: Record<string, boolean> }
export interface Coupled { secure: CoupledRun; stressed: CoupledRun }
export interface Comms { poll: { read_success: number; corrupt_frames_rejected: number; corrupt_accepted: number }; aggregate: { loss: number; raw_error_pct: number; estimated_error_pct: number }[] }
export interface PowerFlow {
  buses: number; iterations: number; min_vm: number; max_vm: number; loss_mw: number; vm: number[];
  n_minus_1: { secure: number; violation: number; islanding: number; diverged: number }; margin: { secure_k: number };
}
export interface ScaleBench {
  meters: number; meters_per_second: number; fleet_step_ms: number; edge_shard_step_ms: number; central_merge_ms: number; anomaly_recall: number;
  aggregation_exact: boolean; anomaly_false_positives: number; memory_mb: number;
}
export interface Act { id: string; panel: string; title: string; narration: string; start: number; end: number }
export interface DemoScript { acts: Act[]; video: boolean }
export interface Ops { t: number[]; f_now: number; max_loading: number; names: string[]; loads: Record<string, number>; loading: Record<string, Num[]> }
export interface Step { step: number; t: number | null; name: string; detail: string }
export interface Cosim {
  steps: number; latency_s: number[];
  stats: { delivered: number; exactly_once_in_order: boolean; retransmissions: number; duplicates_dropped: number; corrupt_rejected: number; gaps: unknown[] };
  comms_down: { edge_trips: number; edge_lost_mw: number; central_trips: number; central_lost_mw: number };
  ns3?: { stats: { delivered: number }; central_trips: Record<string, number>; edge_trips_any_link: number };
}
export interface Cascade { t: number[]; loading: Record<string, Num[]>; trips: unknown[]; lost_mw: number; areas: Record<string, boolean>; steps: Step[] }
export interface Guard {
  edge: { t: number[]; loading: Record<string, Num[]>; trips: unknown[]; lost_mw: number; shed_mw: number; margin_s: number; steps: Step[] };
  hvdc: { shed_mw: number };
}
export interface VoltageHvdc {
  t: number[]; vmin_off: Num[]; vmin_on: Num[]; vmin_oel: Num[]; worst_off: number; worst_on: number; tap_moves: number; shunt_switchings: number; avr_limit_events: number;
  v_oel_early: number; v_base_early: number; oel_active_t: number[]; v_oel_after: number;
}
export interface HvdcTraces {
  nadir_hz: { const: number; support: number; epc: number; fault: number }; p_during_fault_mw: number;
  cases: { dc_fault: { t: number[]; p_b: Num[] }; ac_dip: { t: number[]; v_b: Num[] } };
}
export interface ProtRun { blackout: boolean; gen_trips: unknown[]; shed_mw: number; f: Num[] }
export interface Protection { t: number[]; with_ufls: ProtRun; without_ufls: ProtRun }
export interface Adequacy {
  t: number[]; f_none: Num[]; f_gos: Num[]; derating: { implied_multiplier: number }; max_line_pct: number; insecure_at: number[];
  none: { nadir_hz: number; ufls_mw: number }; grid_os: { nadir_hz: number; guard_mw: number; first_action_s: number };
  risk_model: { corr: number; mae: number; worst_miss: { t: number } };
  sensitivity: { turbine_lag_s: number; ramp_alone_ufls_mw: number; none_ufls_mw: number; grid_os_guard_mw: number }[];
}
export interface ReplayRow { t: number; loads: number[]; f: number; status: string }
export interface Replay { same_sequence: boolean; classifier_matches_csv: boolean; reference: ReplayRow[]; simulated: ReplayRow[] }
