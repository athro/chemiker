"""Tests for optional Jaqpot credential resolution / availability checks.

Uses fake credentials in a tmp dir — never the real ~/.jaqpot.org.
"""

import pytest

from chemiker.config import JaqpotConfig, ChemikerConfig
from chemiker import oracles


def _cfg(tmp_path, enabled=True, make_files=True, key='jq_test', secret='s' * 20):
    if make_files:
        (tmp_path / 'client_key.txt').write_text(key + '\n')
        (tmp_path / 'client_secret.txt').write_text(secret + '\n')
    return JaqpotConfig(enabled=enabled, credentials_dir=str(tmp_path))


def test_default_config_has_jaqpot_disabled():
    assert isinstance(ChemikerConfig().jaqpot, JaqpotConfig)
    assert ChemikerConfig().jaqpot.enabled is False


def test_resolve_credentials_ok(tmp_path):
    creds = oracles.resolve_credentials(_cfg(tmp_path))
    assert creds is not None
    assert creds.client_key == 'jq_test'
    assert creds.client_secret == 's' * 20


def test_resolve_strips_whitespace_and_hides_secret_in_repr(tmp_path):
    creds = oracles.resolve_credentials(_cfg(tmp_path, key='jq_abc', secret='topsecret'))
    assert creds.client_key == 'jq_abc'          # trailing newline stripped
    assert 'topsecret' not in repr(creds)        # secrets not shown in repr
    assert 'jq_abc' not in repr(creds)


def test_missing_credentials_returns_none(tmp_path):
    cfg = _cfg(tmp_path, make_files=False)
    assert oracles.resolve_credentials(cfg) is None
    assert oracles.credentials_present(cfg) is False


def test_partial_credentials_returns_none(tmp_path):
    (tmp_path / 'client_key.txt').write_text('jq_only\n')   # secret missing
    cfg = JaqpotConfig(enabled=True, credentials_dir=str(tmp_path))
    assert oracles.resolve_credentials(cfg) is None


def test_disabled_means_not_available_even_with_creds(tmp_path):
    cfg = _cfg(tmp_path, enabled=False)
    assert oracles.credentials_present(cfg) is True
    assert oracles.jaqpot_available(cfg) is False   # enabled=False gates it off


def test_available_requires_jaqpotpy(tmp_path):
    cfg = _cfg(tmp_path, enabled=True)
    # available iff jaqpotpy is importable
    assert oracles.jaqpot_available(cfg) == oracles.jaqpotpy_installed()


def test_require_credentials_raises_when_missing(tmp_path):
    cfg = _cfg(tmp_path, make_files=False)
    with pytest.raises((FileNotFoundError, RuntimeError)):
        oracles.require_credentials(cfg)


def test_status_keys_no_secrets(tmp_path):
    st = oracles.status(_cfg(tmp_path, key='jq_secretkey', secret='verysecret'))
    assert set(st) >= {'enabled', 'credentials_found', 'jaqpotpy_installed', 'available'}
    assert st['credentials_found'] is True
    # status must not leak secret values
    assert 'jq_secretkey' not in str(st)
    assert 'verysecret' not in str(st)
