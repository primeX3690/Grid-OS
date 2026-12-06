SYNTHETIC DEMO DATA (seed 2026)

Every file is generated, none is real. To use real data, replace the file with the same name/columns: the same loader reads it.
  refinery/   gens + loads CSV  -> gridos.l4_ai.refinery_islanding_io.load_site
  demand/     hourly load,temp  -> gridos.l5_intel.loaders.load_demand_csv
  transformer/ heat-run reports + loading -> gridos.l1_twin.transformer_thermal.load_reports_csv / load_loading_csv
  wildfire/   ignition history -> gridos.l4_ai.wildfire_psps.load_ignition_csv
  hydrogen/   site day + net-back (demo value) -> gridos.l3_packets.curtailment_opt.load_day_csv, gridos.refdata.h2_value_inr_per_kg
  meters/     15-min kWh -> gridos.l5_intel.ami_vee.validate
  templates/  units/ratings/relays/telemetry/disturbance -> gridos data-check <kind> <file>
