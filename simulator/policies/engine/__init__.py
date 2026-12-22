"""Engine policies in native dispatch order. Stage only applies to colocated replay."""

FIXED = "fixed-continuous-batching"
DYNAMIC = "dynamic-continuous-batching"
CACHE = "cache-aware-batching"
LENGTH = "length-aware-batching"
BATCH = "batch-level"
STAGE = "stage-batching"
TPS = "tps-batching"
ISOLATED = "length-isolated-batching"
STICKY = "sticky-session-batching"
MULTI = "multi-stage-batching"
PD = "pd-prefill-batching"

LABELS = {
    FIXED: "Fixed", DYNAMIC: "Dynamic", CACHE: "Cache", LENGTH: "Length",
    BATCH: "Batch", ISOLATED: "Isolated", STICKY: "Sticky", TPS: "TPS",
    MULTI: "Multi", PD: "PD", STAGE: "Stage",
}
BUCKETED = (CACHE, LENGTH, ISOLATED, STICKY, MULTI, PD)
