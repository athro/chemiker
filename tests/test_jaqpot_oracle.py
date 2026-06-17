"""Tests for JaqpotOracle (fake client — no network, no real credentials)."""

from types import SimpleNamespace

import pytest

from chemiker.config import JaqpotConfig, RLConfig, ObjectiveSpec
from chemiker.oracles.jaqpot_oracle import JaqpotOracle, _extract, _dig, _to_float
from chemiker.rl.reward import RewardFunction


class _Feat:
    def __init__(self, key, feature_type='SMILES'):
        self.key = key
        self.feature_type = feature_type


class FakeClient:
    """Mimics both JaqpotApiClient (meta/online) and jaqpotpy.Jaqpot (offline)."""
    def __init__(self, y=1.0, prob1=0.7, in_key='Drug', out_key='Y', int_keys=False,
                 in_domain=True, ood_pct=0.0):
        self.y, self.prob1, self.in_key, self.out_key = y, prob1, in_key, out_key
        self.int_keys = int_keys
        self.in_domain = in_domain
        self.ood_pct = ood_pct
        self.predict_sync_calls = 0
        self.offline_calls = 0
        self.downloads = 0

    def get_model_summary(self, mid):
        return {'name': 'fake', 'modelId': mid,
                'independentFeatures': [_Feat(self.in_key, 'SMILES')],
                'dependentFeatures': [_Feat(self.out_key, 'BOOLEAN')]}

    def _rows(self, rows):
        probs = ({0: 1 - self.prob1, 1: self.prob1} if self.int_keys
                 else {'0': 1 - self.prob1, '1': self.prob1})
        doa = {'BoundingBox': {'outOfDoaPercentage': self.ood_pct, 'inDoa': self.in_domain},
               'majorityVoting': self.in_domain}
        return [{self.out_key: self.y,
                 'jaqpotMetadata': {'probabilities': probs, 'doa': doa}} for _ in rows]

    def predict_sync(self, mid, rows):
        self.predict_sync_calls += 1
        return self._rows(rows)

    def download_model(self, mid):
        self.downloads += 1
        return {'id': mid}

    def predict_offline(self, model_data, rows):
        self.offline_calls += 1
        return SimpleNamespace(predictions=self._rows(rows))


def _oracle(mode='offline', **kw):
    return JaqpotOracle(JaqpotConfig(), mode=mode, client=FakeClient(**kw))


# -------------------------------------------------------------- helpers
def test_dig_tolerates_int_and_str_keys():
    assert _dig({'p': {'1': 0.7}}, 'p.1') == 0.7      # str key
    assert _dig({'p': {1: 0.7}}, 'p.1') == 0.7        # int key (offline)
    assert _dig({'p': {}}, 'p.1') is None


def test_extract_variants():
    row = {'Y': 1.0, 'jaqpotMetadata': {'probabilities': {'1': 0.7}}}
    assert _extract(row, 'jaqpotMetadata.probabilities.1', None) == 0.7
    assert _extract(row, 'Y', None) == 1.0
    assert _extract(row, None, 'Y') == 1.0


# -------------------------------------------------------- offline (default)
def test_offline_default_predict_and_download_cached():
    o = _oracle(y=1.0)
    assert o.mode == 'offline'
    assert o.predict('2082', 'CCO') == 1.0
    o.predict('2082', 'CCN', output_key='Y')
    assert o._pred.offline_calls == 2            # two distinct predicts
    assert o._pred.downloads == 1                # model downloaded once


def test_offline_probability_int_keys():
    o = _oracle(prob1=0.31, int_keys=True)        # offline returns int-keyed probs
    assert o.predict('2082', 'CCO',
                     output_key='jaqpotMetadata.probabilities.1') == 0.31


def test_input_key_autoresolved():
    assert _oracle(in_key='Drug').input_key('2082') == 'Drug'


# ---------------------------------------------------------------- online
def test_online_mode_uses_predict_sync():
    o = _oracle(mode='online', prob1=0.6)
    assert o.predict('2082', 'CCO', output_key='jaqpotMetadata.probabilities.1') == 0.6
    assert o._pred.predict_sync_calls == 1
    assert o._pred.offline_calls == 0


def test_predict_requires_model_id():
    with pytest.raises(ValueError):
        _oracle().predict(None, 'CCO')


def test_predict_batch_chunks_to_max_request():
    # Jaqpot caps at 100 rows/call -> a 250-row batch must become 3 chunked calls.
    o = _oracle(prob1=0.4)
    o.max_request = 100
    vals = o.predict_batch('2082', ['CCO'] * 250,
                           output_key='jaqpotMetadata.probabilities.1')
    assert len(vals) == 250 and all(v == 0.4 for v in vals)
    assert o._pred.offline_calls == 3


def test_bad_mode():
    with pytest.raises(ValueError):
        JaqpotOracle(JaqpotConfig(), mode='bogus', client=FakeClient())


# -------------------------------------------------- reward integration (batched)
def test_reward_score_batch_batches_jaqpot_call():
    cfg = RLConfig(objectives=[ObjectiveSpec(
        name='skin', source='jaqpot', model_id='2082',
        output_key='jaqpotMetadata.probabilities.1',
        goal='minimize', low=0.0, high=1.0, weight=1.0)])
    oracle = _oracle(prob1=0.2)
    rf = RewardFunction(cfg, jaqpot=oracle)
    rewards = rf.score_batch(['CCO', 'CCN', 'c1ccccc1'])
    # minimize P=0.2 -> desirability 0.8 for all
    assert list(rewards) == pytest.approx([0.8, 0.8, 0.8])
    # the whole batch went through ONE offline prediction call
    assert oracle._pred.offline_calls == 1


def test_extract_ad_continuous_and_leverage():
    from chemiker.oracles.jaqpot_oracle import _extract_ad, _method_confidence
    # bounding-box: 25% out -> confidence 0.75
    row = {'jaqpotMetadata': {'doa': {'BoundingBox': {'outOfDoaPercentage': 25.0, 'inDoa': True},
                                      'majorityVoting': True}}}
    ad = _extract_ad(row)
    assert ad['in_domain'] is True and ad['confidence'] == pytest.approx(0.75)
    # leverage beyond threshold -> decays
    assert _method_confidence({'leverage': 2.0, 'hStar': 1.0}) == pytest.approx(0.5)
    assert _method_confidence({'leverage': 0.5, 'hStar': 1.0}) == 1.0
    assert _method_confidence({'inDoa': False}) == 0.0


def test_predict_batch_doa_returns_ad():
    o = _oracle(prob1=0.3, in_domain=False, ood_pct=100.0)
    pairs = o.predict_batch_doa('2082', ['CCO', 'CCN'],
                                output_key='jaqpotMetadata.probabilities.1')
    assert [v for v, _ in pairs] == [0.3, 0.3]
    assert all(ad['in_domain'] is False and ad['confidence'] == 0.0 for _, ad in pairs)


def test_reward_hard_gate_out_of_domain():
    cfg = RLConfig(objectives=[ObjectiveSpec(
        name='skin', source='jaqpot', model_id='2082',
        output_key='jaqpotMetadata.probabilities.1', goal='minimize',
        low=0.0, high=1.0, weight=1.0, require_in_domain=True)])  # legacy hard gate
    rf = RewardFunction(cfg, jaqpot=_oracle(prob1=0.1, in_domain=False, ood_pct=100.0))
    assert rf.score_batch(['CCO'])[0] == 0.0
    rf2 = RewardFunction(cfg, jaqpot=_oracle(prob1=0.1, in_domain=True))
    assert rf2.score_batch(['CCO'])[0] == pytest.approx(0.9)


def test_reward_soft_ad_scales_by_confidence():
    # minimize P=0.1 -> desirability 0.9; AD confidence 0.5 (50% out of domain)
    base = dict(name='skin', source='jaqpot', model_id='2082',
                output_key='jaqpotMetadata.probabilities.1', goal='minimize',
                low=0.0, high=1.0, weight=1.0)
    # soft, no floor -> 0.9 * 0.5 = 0.45
    cfg = RLConfig(objectives=[ObjectiveSpec(ad='soft', ad_floor=0.0, **base)])
    rf = RewardFunction(cfg, jaqpot=_oracle(prob1=0.1, in_domain=True, ood_pct=50.0))
    assert rf.score_batch(['CCO'])[0] == pytest.approx(0.45)
    # soft with floor 0.3 -> factor 0.3 + 0.7*0.5 = 0.65 -> 0.9*0.65 = 0.585
    cfg2 = RLConfig(objectives=[ObjectiveSpec(ad='soft', ad_floor=0.3, **base)])
    rf2 = RewardFunction(cfg2, jaqpot=_oracle(prob1=0.1, in_domain=True, ood_pct=50.0))
    assert rf2.score_batch(['CCO'])[0] == pytest.approx(0.585)


def test_reward_batch_invalid_smiles_skipped():
    cfg = RLConfig(objectives=[ObjectiveSpec(
        name='skin', source='jaqpot', model_id='2082',
        output_key='jaqpotMetadata.probabilities.1', goal='minimize',
        low=0.0, high=1.0, weight=1.0)])
    rf = RewardFunction(cfg, jaqpot=_oracle(prob1=0.2))
    rewards = rf.score_batch(['CCO', 'not_a_mol'])
    assert rewards[0] == pytest.approx(0.8)
    assert rewards[1] == 0.0
