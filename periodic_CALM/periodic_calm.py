# ---------------------------------------------------------------------------
# Top-level convenience re-exports for periodic_CALM.
# ---------------------------------------------------------------------------
from periodic_CALM.src.calm import (  # noqa: F401
    calm_detect,
    calm_score_per_cycle,
    calm_threshold_from_training,
    cyclic_std,
    cyclic_template,
)
from periodic_CALM.src.detector import AnomalyDetector, DetectionResult  # noqa: F401
from periodic_CALM.src.envelope import (  # noqa: F401
    EnvelopeResult,
    build_cyclic_envelope,
    envelope_detect,
    envelope_violation_per_cycle,
)
from periodic_CALM.utils.par_plotting import (  # noqa: F401
    generate_data_v2,
    generate_data_v2_pure,
    generate_PAR1,
    generate_Z,
    plot_par_article_figure,
    s_periodic,
)
from periodic_CALM.utils.signal_utils import (  # noqa: F401
    extract_cycles,
    generate_cyclic_data,
    n_full_cycles,
    phase_axis,
)
