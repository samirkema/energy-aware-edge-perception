# Laptop energy telemetry: REVIEW

December 3, 2026. RTX 5060 Laptop GPU, NVIDIA driver 591.91, Windows 11 / WSL2. The evidence supports a telemetry failure that is reproducible outside Ubuntu and outside our Python NVML binding. It does not establish the exact driver, firmware or power-state root cause.

| Experiment | Observation | Conclusion |
|---|---|---|
| F2G original/MoE energy, four pairs | Counter implies 4.9-12.0 kW; power integral suggests 8.250 -> 7.900 J/object | Energy saving remains diagnostic; accepted ratio withheld |
| Concurrent Windows/WSL clock probe | 661 seconds, all 65 windows pass; all energy intervals covered | Relative clocks agree during this workload; sensor accuracy is separate |
| Native Windows NVML, explicit C ABI, 30 seconds | Counter implies 100.8 kW; 16 power samples exceed 500 W, six are nonpositive | Failure also occurs outside WSL and without pynvml |
| NVIDIA's own Windows `nvidia-smi`, 20 seconds | 35 records; five power readings exceed 500 W, peak **2,090,335.25 W** | Our integration arithmetic cannot explain these raw vendor-tool readings |
| Later native probe, refresh NVML state for every query, 30 seconds | Counter still implies **48.0 kW**, roughly 5,250x the power integral | Handle refresh did not restore valid energy measurements |

Native checks launch no model workload; existing background activity is uncontrolled. They are not matched load trials, independent power calibration or evidence that every under-load power sample is wrong. All use the same GPU sensors/driver. The later fresh-handle check's power readings look plausible, but its counter and query-latency checks fail; do not select the plausible channel as validated ground truth.

The F2G run's separate initial latency control also contains one 51.869-second prediction. Its cause is unknown and its REVIEW flag remains. Preserve the earlier four-way timing results and the measured 186-object accuracy results separately.

## Evidence

- `results/moe-energy-20261203-162515-236488413/`
- `results/host-clock-repeat-20261203T082508-767272Z.json`
- `results/windows-energy-check-20261203T084501-051622Z/`
- `results/windows-smi-power-20261203T084701-693628Z/`
- `results/windows-energy-check-20261203T131336-771811Z/`

Raw CSVs are preserved; numerical summaries were recomputed. The CLI summary handles spaces in NVIDIA's column headers and retains N/A rather than treating it as zero. Four host-probe tests and seven existing energy-analysis tests pass.

## Next useful check

Before preparing F2G on the RTX 4060 PC, run these from this repository in **Windows PowerShell**, with Windows Python installed:

```powershell
py -3 scripts/check_f2g_energy_host.py
py -3 scripts/check_f2g_energy_host.py --cli-only --seconds 20
```

No Torch, model, dataset or Python NVML package is needed. Results save in `f2g-profile-results/`. Inspect both reports before starting an energy workload. Passing this short background-activity check is only a prerequisite: repeat validation under F2G load. GPU energy must compare original/optimized variants on the same PC; do not combine desktop joules with laptop latency as one operating point.

For the laptop, hold energy claims while proceeding with combined RADIO+MoE dataset accuracy and implementation work. Preserve exact driver versions for any later driver-change experiment; a driver update or reset is not a demonstrated fix here. Do not clip spikes, guess a counter scaling factor, or loosen the acceptance gate to obtain a result.

## Reference and tested hypothesis

The [NVML API specification](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) defines power as unsigned 32-bit milliwatts and total energy as unsigned 64-bit millijoules. The native probe uses these signatures directly.

A [firsthand report about RTX 5070 Laptop / driver 610.47](https://forums.developer.nvidia.com/t/nvml-dll-610-47-access-violation-in-nvmldevicegetutilizationrates-after-rtd3-power-cycle-stale-rusd-mapping-bug-6740612/382709) describes stale NVML state after runtime power transitions and a handle-refresh workaround. That is a different device, driver and failure; it motivated a limited test, not a diagnosis of this laptop. Our refresh test failed to restore counter validity. A separate [counter/power disagreement report](https://forums.developer.nvidia.com/t/value-from-nvmldevicegettotalenergyconsumption-seems-to-be-off-by-a-factor/336318) also provides context, not a correction factor or confirmed fix.

## Statement for the report

Ready to adapt for the paper or course report:

> Energy per object could not be measured reliably on the RTX 5060 Laptop GPU. During a 661-second original-versus-MoE workload, the NVML cumulative energy counter disagreed with the integrated power readings by a factor of 71-177, implying 4.9-12.0 kW, while host clocks agreed throughout. The same failure appeared outside WSL with native Windows NVML and with NVIDIA's own `nvidia-smi`, which reported power up to 2.09 MW; refreshing NVML handles did not help. We therefore report no energy results for this platform and make no energy-saving claim. All latency, throughput and accuracy results are unaffected, because they do not depend on these sensors.

Optional next round (workflow O3): repeat the telemetry preflight on the RTX 4060 PC before deciding whether energy can be measured there.
