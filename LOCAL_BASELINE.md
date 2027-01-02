# Fast local survey baseline

User accepted on 2027-01-02, based on a cropped 30-second video tested in
the local dashboard on port 8502. Code baseline: 27723b1.

The user reported fast processing, good guardrail detection with advanced
settings enabled, and successful result display. Some light poles were
missed. This is qualitative feedback, not a timed benchmark or accuracy
measurement. Exact slider values and checkbox states were not captured.

Active models: models/roadside-combined-v5.pt and models/guardrail-specialist.pt.
Input size: 640. Additional guardrail crop searches require Recover weak
guardrails. This app does not currently load the Colab epoch-89 checkpoint.

Preserve this baseline before further edits. Benchmark the same clip and
settings before and after speed changes, checking guardrail and pole recall.
Do not disable recovery merely to obtain a faster timing. Validate longer
videos and result persistence separately.

Next priorities: measure runtime by stage, improve map playback and asset
inspection, then investigate missed poles. Guardrail SAM 2 segmentation
remains a separate experiment requiring real-video validation.
