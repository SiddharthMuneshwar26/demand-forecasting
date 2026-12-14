"""Every branch of the promote / keep / fallback policy."""

from forecasting.retrain import FALLBACK, KEEP, PROMOTE, decide

SN = {"WAPE": 15.0, "Bias": -5.0}


def test_promote_when_challenger_better_and_unbiased(base_cfg):
    d = decide({"WAPE": 8.0, "Bias": -2.0}, {"WAPE": 7.0, "Bias": 1.0}, SN, True, base_cfg)
    assert d.action == PROMOTE and d.served_model == "challenger"


def test_keep_when_challenger_not_better(base_cfg):
    d = decide({"WAPE": 7.0, "Bias": -2.0}, {"WAPE": 7.5, "Bias": 1.0}, SN, True, base_cfg)
    assert d.action == KEEP and d.served_model == "champion"


def test_keep_when_challenger_too_biased(base_cfg):
    d = decide({"WAPE": 8.0, "Bias": -2.0}, {"WAPE": 7.0, "Bias": 14.0}, SN, True, base_cfg)
    assert d.action == KEEP and "bias" in d.reason


def test_fallback_on_data_quality_failure(base_cfg):
    d = decide({"WAPE": 8.0, "Bias": 0.0}, {"WAPE": 7.0, "Bias": 0.0}, SN, False, base_cfg)
    assert d.action == FALLBACK and d.served_model == "SeasonalNaive"


def test_fallback_when_both_worse_than_seasonal_naive(base_cfg):
    d = decide({"WAPE": 18.0, "Bias": 0.0}, {"WAPE": 17.0, "Bias": 0.0}, SN, True, base_cfg)
    assert d.action == FALLBACK and "SeasonalNaive" in d.reason


def test_fallback_when_nothing_trained(base_cfg):
    assert decide(None, None, SN, True, base_cfg).action == FALLBACK


def test_promote_when_no_champion_exists(base_cfg):
    assert decide(None, {"WAPE": 7.0, "Bias": 0.0}, SN, True, base_cfg).action == PROMOTE
